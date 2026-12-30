"""Exact-target particle filter for the continuous-time random-scan heat-bath (Glauber) Ising HMM.

Each particle holds the state at the window start s0 and, for every edge, the list of heat-bath
events (times, outcomes) in (s0, t]; events at an edge arrive as a Poisson(rho)-per-day process that
does not depend on the state (uniformisation), and an event resamples x_e from the heat-bath
conditional given the neighbours at that time ("virtual" events keep the value).

Rejuvenation after resampling (resample-move, Gilks & Berzuini 2001) uses two kernels that leave
p(path in window | x(s0), y in window) invariant:
  (a) Gibbs on each event outcome given all event times (Bernoulli, local terms only);
  (b) Rao & Teh (2013) refresh of the virtual event times of each edge given the trajectory:
      real flips are kept, virtual events are redrawn as a Poisson process with rate
      rho * P(heat-bath keeps the current value | neighbours), by thinning a rate-rho process.
The filtering target is therefore unchanged by the moves (no approximation of the transition).
Window length L (days) is a parameter of the comparator; edges without events in the window keep
x(s0) and cannot be rejuvenated, so diversity needs rho*L of a few.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _sig(z):
    if z >= 0:
        return 1.0 / (1.0 + np.exp(-z))
    ez = np.exp(z)
    return ez / (1.0 + ez)


@njit(cache=True)
def _val(x0, cnt, tm, bo, r, e, tau):
    """state of edge e of particle r just before or at time tau (last event with time <= tau)"""
    v = x0[r, e]
    for k in range(cnt[r, e]):
        if tm[r, e, k] <= tau:
            v = bo[r, e, k]
        else:
            break
    return v


@njit(cache=True)
def _nsum(x0, cnt, tm, bo, r, e, tau, ptr, idx, skip, ops):
    s = 0
    for q in range(ptr[e], ptr[e + 1]):
        f = idx[q]
        if f == skip:
            continue
        s += _val(x0, cnt, tm, bo, r, f, tau)
        ops[4] += cnt[r, f] + 1          # comparisons in the scan
    return s


@njit(cache=True)
def propagate_day(x0, cnt, tm, bo, tstart, rho, h, J, ptr, idx, C, ops):
    """Bootstrap step: simulate the events of (tstart, tstart+1] for all particles, append them.
    Returns the number of capacity overflows (should be 0)."""
    R, E = x0.shape
    over = 0
    for r in range(R):
        # current state at tstart
        x = np.empty(E, np.int8)
        for e in range(E):
            x[e] = _val(x0, cnt, tm, bo, r, e, tstart)
        n = np.random.poisson(rho * E)
        ops[1] += 1
        times = np.sort(np.random.random(n)) + tstart
        for i in range(n):
            e = np.random.randint(E)
            f = h[e]
            for q in range(ptr[e], ptr[e + 1]):
                f += J * x[idx[q]]
            b = 1 if np.random.random() < _sig(f) else 0
            ops[0] += ptr[e + 1] - ptr[e]; ops[3] += 1; ops[1] += 3
            x[e] = b
            c = cnt[r, e]
            if c >= C:
                over += 1
                continue
            tm[r, e, c] = times[i]
            bo[r, e, c] = b
            cnt[r, e] = c + 1
    return over


@njit(cache=True)
def state_at(x0, cnt, tm, bo, tau):
    R, E = x0.shape
    X = np.empty((R, E), np.int8)
    for r in range(R):
        for e in range(E):
            X[r, e] = _val(x0, cnt, tm, bo, r, e, tau)
    return X


@njit(cache=True)
def resample_copy(ia, x0, cnt, tm, bo):
    x0n = x0[ia].copy(); cntn = cnt[ia].copy(); tmn = tm[ia].copy(); bon = bo[ia].copy()
    return x0n, cntn, tmn, bon


@njit(cache=True)
def gibbs_outcomes(x0, cnt, tm, bo, r, s0, tend, obs_t, cum, h, J, ptr, idx, ops):
    """(a) one systematic sweep of Gibbs updates over all event outcomes of particle r."""
    E = x0.shape[1]
    nobs = obs_t.shape[0]
    for e in range(E):
        for k in range(cnt[r, e]):
            tk = tm[r, e, k]
            tn = tm[r, e, k + 1] if k + 1 < cnt[r, e] else tend + 1.0
            lp = np.zeros(2)
            f = h[e] + J * _nsum(x0, cnt, tm, bo, r, e, tk, ptr, idx, -1, ops)
            pe = _sig(f)
            lp[1] += np.log(pe + 1e-300); lp[0] += np.log(1.0 - pe + 1e-300)
            ops[0] += ptr[e + 1] - ptr[e]; ops[3] += 1
            # neighbours' events inside [tk, tn) depend on x_e
            for q in range(ptr[e], ptr[e + 1]):
                g = idx[q]
                for j in range(cnt[r, g]):
                    tj = tm[r, g, j]
                    if tj <= tk:
                        continue
                    if tj >= tn:
                        break
                    base = h[g] + J * _nsum(x0, cnt, tm, bo, r, g, tj, ptr, idx, e, ops)
                    bg = bo[r, g, j]
                    for b in range(2):
                        pg = _sig(base + J * b)
                        lp[b] += np.log((pg if bg == 1 else 1.0 - pg) + 1e-300)
                    ops[0] += ptr[g + 1] - ptr[g]; ops[3] += 2
            # observations of e at integer times in [tk, tn): obs_t are consecutive days, cum = prefix sums
            if nobs > 0:
                first = obs_t[0]
                i0 = int(np.ceil(tk - first))
                i1 = int(np.ceil(tn - first))
                i0 = min(max(i0, 0), nobs); i1 = min(max(i1, 0), nobs)
                lp[1] += cum[i1, e] - cum[i0, e]
                ops[0] += 1
            m = max(lp[0], lp[1])
            p1 = np.exp(lp[1] - m) / (np.exp(lp[0] - m) + np.exp(lp[1] - m))
            bo[r, e, k] = 1 if np.random.random() < p1 else 0
            ops[1] += 1


@njit(cache=True)
def gibbs_x0(x0, cnt, tm, bo, r, s0, tend, obs_t, cum, h, J, ptr, idx, ops):
    """(c) Gibbs sweep over the window-start state of particle r. Valid only while the window starts at
    time 0, where x(0) has the known stationary Ising prior: p(x0_e | rest) = prior conditional
    x neighbours' event outcomes before e's first event x observations of e before its first event."""
    E = x0.shape[1]
    nobs = obs_t.shape[0]
    for e in range(E):
        tk = s0
        tn = tm[r, e, 0] if cnt[r, e] > 0 else tend + 1.0
        lp = np.zeros(2)
        f = h[e] + J * _nsum(x0, cnt, tm, bo, r, e, tk, ptr, idx, -1, ops)
        pe = _sig(f)
        lp[1] += np.log(pe + 1e-300); lp[0] += np.log(1.0 - pe + 1e-300)
        ops[0] += ptr[e + 1] - ptr[e]; ops[3] += 1
        for q in range(ptr[e], ptr[e + 1]):
            g = idx[q]
            for j in range(cnt[r, g]):
                tj = tm[r, g, j]
                if tj <= tk:
                    continue
                if tj >= tn:
                    break
                base = h[g] + J * _nsum(x0, cnt, tm, bo, r, g, tj, ptr, idx, e, ops)
                bg = bo[r, g, j]
                for b in range(2):
                    pg = _sig(base + J * b)
                    lp[b] += np.log((pg if bg == 1 else 1.0 - pg) + 1e-300)
                ops[0] += ptr[g + 1] - ptr[g]; ops[3] += 2
        if nobs > 0:
            first = obs_t[0]
            i0 = int(np.ceil(tk - first))
            i1 = int(np.ceil(tn - first))
            i0 = min(max(i0, 0), nobs); i1 = min(max(i1, 0), nobs)
            lp[1] += cum[i1, e] - cum[i0, e]
            ops[0] += 1
        m = max(lp[0], lp[1])
        p1 = np.exp(lp[1] - m) / (np.exp(lp[0] - m) + np.exp(lp[1] - m))
        x0[r, e] = 1 if np.random.random() < p1 else 0
        ops[1] += 1


@njit(cache=True)
def refresh_times(x0, cnt, tm, bo, r, s0, tend, rho, h, J, ptr, idx, C, ops):
    """(b) Rao-Teh: for each edge, keep real flips, redraw virtual events by thinning.
    Edges are processed one at a time (each step is an exact conditional update given the rest)."""
    E = x0.shape[1]
    over = 0
    T = tend - s0
    nt = np.empty(C); nb = np.empty(C, np.int8)
    for e in range(E):
        # real flips of e
        v = x0[r, e]
        nreal = 0
        rt = np.empty(cnt[r, e]); rb = np.empty(cnt[r, e], np.int8)
        for k in range(cnt[r, e]):
            if bo[r, e, k] != v:
                rt[nreal] = tm[r, e, k]; rb[nreal] = bo[r, e, k]; nreal += 1
                v = bo[r, e, k]
        # candidate virtual events: Poisson(rho*T) uniform in (s0, tend]
        nc = np.random.poisson(rho * T)
        ct = np.sort(np.random.random(nc)) * T + s0
        ops[1] += 1 + nc
        # merge: walk candidates in time, accept with P(keep current value | neighbours at tau)
        n = 0
        ir = 0
        cur = x0[r, e]
        for i in range(nc):
            tau = ct[i]
            while ir < nreal and rt[ir] <= tau:
                if n < C:
                    nt[n] = rt[ir]; nb[n] = rb[ir]; n += 1
                else:
                    over += 1
                cur = rb[ir]; ir += 1
            f = h[e] + J * _nsum(x0, cnt, tm, bo, r, e, tau, ptr, idx, -1, ops)
            p1 = _sig(f)
            pk = p1 if cur == 1 else 1.0 - p1
            ops[0] += ptr[e + 1] - ptr[e]; ops[3] += 1
            if np.random.random() < pk:
                if n < C:
                    nt[n] = tau; nb[n] = cur; n += 1
                else:
                    over += 1
        while ir < nreal:
            if n < C:
                nt[n] = rt[ir]; nb[n] = rb[ir]; n += 1
            else:
                over += 1
            ir += 1
        for k in range(n):
            tm[r, e, k] = nt[k]; bo[r, e, k] = nb[k]
        cnt[r, e] = n
    return over


@njit(cache=True)
def advance_window(x0, cnt, tm, bo, newstart):
    """drop events with time <= newstart, folding them into x0"""
    R, E = x0.shape
    for r in range(R):
        for e in range(E):
            c = cnt[r, e]
            k = 0
            while k < c and tm[r, e, k] <= newstart:
                x0[r, e] = bo[r, e, k]
                k += 1
            if k > 0:
                for j in range(k, c):
                    tm[r, e, j - k] = tm[r, e, j]; bo[r, e, j - k] = bo[r, e, j]
                cnt[r, e] = c - k


class PFX:
    """usage per day t: (t>0) predict(); X = states(); ... update(on, dH, rng) after observing."""

    def __init__(self, R, L, M, rho, h, J, g, X0, C=None, x0_prior=True):
        """x0_prior: X0 are draws from the stationary prior, so the window-start state may be moved by
        Gibbs (move c) while the window still starts at time 0."""
        self.x0_prior = x0_prior
        self.R, self.L, self.M, self.rho, self.J = R, L, M, rho, J
        self.E = g['E']
        self.h = np.full(self.E, h) if np.ndim(h) == 0 else np.asarray(h, float)
        self.ptr, self.idx = g['ptr'], g['idx']
        lam = rho * (L + 1)
        self.C = C or int(np.ceil(2 * lam + 12 * np.sqrt(2 * lam + 1) + 16))
        self.x0 = X0.astype(np.int8).copy()
        self.cnt = np.zeros((R, self.E), np.int32)
        self.tm = np.zeros((R, self.E, self.C))
        self.bo = np.zeros((R, self.E, self.C), np.int8)
        self.s0 = 0.0
        self.t = 0.0
        self.obs_t = np.zeros(0); self.obs_dH = np.zeros((0, self.E))
        self.ops = np.zeros(5, np.int64)
        self.over = 0
        self.ess = []
        self.diag = dict(frozen=[], uniq_x0=[], uniq_now=[], moved=[])

    def predict(self):
        self.over += propagate_day(self.x0, self.cnt, self.tm, self.bo, self.t, self.rho, self.h, self.J,
                                   self.ptr, self.idx, self.C, self.ops)
        if self.over:
            raise RuntimeError('PFX event capacity overflow (C=%d)' % self.C)
        self.t += 1.0

    def summary(self):
        return {k: float(np.mean(v)) if v else None for k, v in self.diag.items()}

    def states(self):
        return state_at(self.x0, self.cnt, self.tm, self.bo, self.t)

    def update(self, on, dH, rng):
        X = self.states()
        ll = X[:, on] @ dH
        w = np.exp(ll - ll.max()); w /= w.sum()
        self.ess.append(1.0 / (self.R * float((w ** 2).sum())))
        c = np.cumsum(w); c[-1] = 1.0
        ia = np.searchsorted(c, (rng.random_sample() + np.arange(self.R)) / self.R)
        self.x0, self.cnt, self.tm, self.bo = resample_copy(ia, self.x0, self.cnt, self.tm, self.bo)
        row = np.zeros(self.E); row[on] = dH
        self.obs_t = np.append(self.obs_t, self.t)
        self.obs_dH = np.vstack([self.obs_dH, row[None, :]])
        cum = np.vstack([np.zeros((1, self.E)), np.cumsum(self.obs_dH, axis=0)])
        Xb = self.states()
        if self.rho > 0:
            for r in range(self.R):
                for _ in range(self.M):
                    self.over += refresh_times(self.x0, self.cnt, self.tm, self.bo, r, self.s0, self.t, self.rho,
                                               self.h, self.J, self.ptr, self.idx, self.C, self.ops)
                    gibbs_outcomes(self.x0, self.cnt, self.tm, self.bo, r, self.s0, self.t, self.obs_t, cum,
                                   self.h, self.J, self.ptr, self.idx, self.ops)
                    if self.s0 == 0.0 and self.x0_prior:
                        gibbs_x0(self.x0, self.cnt, self.tm, self.bo, r, self.s0, self.t, self.obs_t, cum,
                                 self.h, self.J, self.ptr, self.idx, self.ops)
        if self.over:
            raise RuntimeError('PFX event capacity overflow (C=%d)' % self.C)
        Xa = self.states()
        d = self.diag
        d['moved'].append(float(np.mean(np.any(Xa != Xb, axis=1))))
        d['frozen'].append(float(np.mean(self.cnt == 0)))
        d['uniq_x0'].append(len(np.unique(self.x0, axis=0)) / self.R)
        d['uniq_now'].append(len(np.unique(Xa, axis=0)) / self.R)
        # keep at most L days in the window
        if self.t - self.s0 > self.L:
            ns = self.t - self.L
            advance_window(self.x0, self.cnt, self.tm, self.bo, ns)
            keep = self.obs_t > ns
            self.obs_t = self.obs_t[keep]; self.obs_dH = self.obs_dH[keep]
            self.s0 = ns
