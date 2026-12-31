"""PLAN H1 v2.4: filtering a partially observed continuous-time Glauber Ising field.

World: L x L periodic, J = 1, h = 0, spin i flips at rate k0 / (1 + exp(beta dE_i)), k0 = 1 (tau_w = 1).
Simulated exactly with the random-site Poisson clock: events at total rate n k0, a uniformly chosen site flips
with probability 1 / (1 + exp(beta dE)).  Observations at Poisson times (rate r_obs), m_obs sensors read through
a binary symmetric channel with flip probability q.

Filters: exact (uniformization on 2^n states), prior (stationary), bootstrap PF with exact Glauber proposals,
factorized mean-field filter (singleton blocks), Boyen-Koller block filter (2x2 blocks).  Both cheap filters are
the same block-filter code with different block partitions.
"""
import numpy as np
import scipy.sparse as sp
from numba import njit

K0 = 1.0
DT_ODE = 0.01
NMAX = 1024
BETA_C = 0.5 * np.log(1 + np.sqrt(2))


# ---------------------------------------------------------------- lattice and sensors
def lattice(L):
    n = L * L
    nb = np.zeros((n, 4), np.int64)
    for r in range(L):
        for c in range(L):
            i = r * L + c
            nb[i] = [((r - 1) % L) * L + c, ((r + 1) % L) * L + c, r * L + (c - 1) % L, r * L + (c + 1) % L]
    return nb


def sensors(L, m_obs):
    """Plan section 2: sites (i, j) with i, j in {0, floor(L/2)}."""
    h = L // 2
    if m_obs == 2:
        pts = [(0, 0), (h, h)]
    elif m_obs == 4:
        pts = [(0, 0), (0, h), (h, 0), (h, h)]
    else:
        raise ValueError
    return np.array([r * L + c for r, c in pts], np.int64)


def blocks_2x2(L):
    """2x2 blocks from the origin; at odd L the last row/column blocks are smaller (plan section 3)."""
    out = []
    for r0 in range(0, L, 2):
        for c0 in range(0, L, 2):
            out.append([r * L + c for r in range(r0, min(r0 + 2, L)) for c in range(c0, min(c0 + 2, L))])
    return out


# ---------------------------------------------------------------- exact state space
def all_states(n):
    idx = np.arange(2 ** n, dtype=np.int64)
    return (((idx[:, None] >> np.arange(n)) & 1) * 2 - 1).astype(np.int8)   # bit i = 1 -> spin +1


def stationary(S, nb, beta):
    E = -0.5 * (S[:, :, None] * S[:, nb]).sum((1, 2))   # each bond counted twice -> 0.5
    w = np.exp(-beta * (E - E.min()))
    return w / w.sum()


def generator(S, nb, beta):
    N, n = S.shape
    rows, cols, vals = [], [], []
    loc = (S[:, nb]).sum(2)                    # sum of neighbour spins, (N, n)
    dE = 2.0 * S * loc
    rate = K0 / (1.0 + np.exp(beta * dE))
    idx = np.arange(N)
    for i in range(n):
        rows.append(idx); cols.append(idx ^ (1 << i)); vals.append(rate[:, i])
    Q = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    exit_ = np.asarray(Q.sum(1)).ravel()
    return Q, exit_


class Uniformizer:
    def __init__(self, Q, exit_):
        self.Lam = float(exit_.max())
        N = Q.shape[0]
        self.PT = (sp.identity(N, format='csr') + (Q - sp.diags(exit_)) / self.Lam).T.tocsr()   # row-vector p @ P

    def propagate(self, p, t, tol=1e-13):
        if t <= 0:
            return p
        a = self.Lam * t
        kmax = int(a + 10 * np.sqrt(a) + 30)
        logw = -a; w = np.exp(logw)
        out = w * p; v = p; acc = w; k = 0
        while k < kmax and 1 - acc > tol:
            k += 1
            v = self.PT @ v
            logw += np.log(a) - np.log(k); w = np.exp(logw)
            out = out + w * v; acc += w
        return out / out.sum()


# ---------------------------------------------------------------- world simulation
@njit(cache=True)
def _glauber_events(s, nb, beta, nev, u_site, u_acc):
    n = s.shape[0]
    for e in range(nev):
        i = int(u_site[e] * n)
        loc = s[nb[i, 0]] + s[nb[i, 1]] + s[nb[i, 2]] + s[nb[i, 3]]
        dE = 2.0 * s[i] * loc
        if u_acc[e] < 1.0 / (1.0 + np.exp(beta * dE)):
            s[i] = -s[i]


def simulate_world(L, m_obs, q, r_obs, beta, T, seed):
    rng = np.random.default_rng(seed)
    n = L * L; nb = lattice(L); sens = sensors(L, m_obs)
    if n <= 16:
        S = all_states(n); pi = stationary(S, nb, beta)
        s = S[rng.choice(len(pi), p=pi)].copy()
    else:
        raise ValueError('exact stationary start needs n <= 16')
    t = 0.0; times, ys, truth = [], [], []
    while True:
        gap = rng.exponential(1.0 / r_obs)
        if t + gap > T:
            break
        nev = rng.poisson(n * K0 * gap)
        _glauber_events(s, nb, beta, nev, rng.random(nev), rng.random(nev))
        t += gap
        flip = rng.random(len(sens)) < q
        y = np.where(flip, -s[sens], s[sens]).astype(np.int8)
        times.append(t); ys.append(y); truth.append(s.copy())
    return dict(t=np.array(times), y=np.array(ys), truth=np.array(truth), sens=sens, nb=nb, L=L, n=n, q=q,
                beta=beta, m_obs=m_obs, r_obs=r_obs)


def hidden_sites(W):
    return np.setdiff1d(np.arange(W['n']), W['sens'])


# ---------------------------------------------------------------- exact and prior filters
def run_exact(W, S=None, U=None, pi=None):
    n, q, sens = W['n'], W['q'], W['sens']
    if S is None:
        S = all_states(n)
    if pi is None:
        pi = stationary(S, W['nb'], W['beta'])
    if U is None:
        U = Uniformizer(*generator(S, W['nb'], W['beta']))
    hid = hidden_sites(W)
    Ssens = S[:, sens]; bitp = (S > 0)
    p = pi.copy(); tp = 0.0
    Ls, Lh, Lps, Lph, MG = [], [], [], [], []
    pmarg_prior = bitp.T.astype(float) @ pi           # stationary marginals (0.5 by symmetry)
    for k in range(len(W['t'])):
        p = U.propagate(p, W['t'][k] - tp); tp = W['t'][k]
        y = W['y'][k]
        lik = np.prod(np.where(Ssens == y[None, :], 1 - q, q), axis=1)
        pred = float(p @ lik); Ls.append(-np.log(pred))
        Lps.append(-np.log(float(pi @ lik)))
        p = p * lik / pred
        mall = bitp.T.astype(float) @ p; MG.append(mall)
        m = mall[hid]
        tr = W['truth'][k][hid] > 0
        Lh.append(float(np.mean(-np.log(np.clip(np.where(tr, m, 1 - m), 1e-300, None)))))
        mp = pmarg_prior[hid]
        Lph.append(float(np.mean(-np.log(np.where(tr, mp, 1 - mp)))))
    return dict(exact_s=np.array(Ls), exact_h=np.array(Lh), prior_s=np.array(Lps), prior_h=np.array(Lph), marg=np.array(MG))


# ---------------------------------------------------------------- particle filter
@njit(cache=True)
def _pf_propagate(P, nb, beta, nev, seedbase):
    # each particle: its own Poisson number of random-site events; random numbers from a per-call seed
    np.random.seed(seedbase)
    n = P.shape[1]
    for a in range(P.shape[0]):
        for e in range(nev[a]):
            i = int(np.random.random() * n)
            loc = P[a, nb[i, 0]] + P[a, nb[i, 1]] + P[a, nb[i, 2]] + P[a, nb[i, 3]]
            dE = 2.0 * P[a, i] * loc
            if np.random.random() < 1.0 / (1.0 + np.exp(beta * dE)):
                P[a, i] = -P[a, i]


def run_pf(W, N, seed, S0=None):
    """Bootstrap PF, one replicate.  Returns per-observation sensor loss, hidden loss, ESS, clip count."""
    # Common random numbers across N (plan section 5), as far as a resampling filter allows: the same filter seed
    # for every N, and nested initial particles (the first N of one draw of NMAX); later streams differ with N.
    rng = np.random.default_rng([seed, 1])
    n, q, sens, nb, beta = W['n'], W['q'], W['sens'], W['nb'], W['beta']
    hid = hidden_sites(W)
    if S0 is None:
        S0 = all_states(n)
    pi = stationary(S0, nb, beta)
    init = np.random.default_rng([seed, 0]).choice(len(pi), size=max(N, NMAX), p=pi)[:N]
    P = S0[init].copy()
    tp = 0.0
    Ls, Lh, ess, clips, MG, ccost = [], [], [], [], [], []
    for k in range(len(W['t'])):
        gap = W['t'][k] - tp; tp = W['t'][k]
        nev = rng.poisson(n * K0 * gap, size=N).astype(np.int64)
        _pf_propagate(P, nb, beta, nev, int(rng.integers(2 ** 31 - 1)))
        y = W['y'][k]
        lik = np.prod(np.where(P[:, sens] == y[None, :], 1 - q, q), axis=1)
        pred = lik.mean(); Ls.append(-np.log(pred))
        w = lik / lik.sum(); ess.append(1.0 / np.sum(w ** 2))
        tr = W['truth'][k][hid] > 0
        Wp = (w[:, None] * (P[:, hid] > 0)).sum(0)                 # weighted marginal P(s=+1), before resampling
        pc = (N * Wp + 0.5) / (N + 1)                              # plan v2.1 clipping rule
        tr = W['truth'][k][hid] > 0
        pt = np.where(tr, pc, 1 - pc)
        MG.append(pc)
        Ph = P[:, hid] > 0
        agree = Ph.all(0) | (~Ph).all(0)
        clips.append(int(np.sum(agree)))                           # hidden sites where every particle agrees
        right = agree & (Ph[0] == tr)
        ccost.append(float(np.sum(right) * -np.log((N + 0.5) / (N + 1)) / len(hid)))   # nats added by clipping
        Lh.append(float(np.mean(-np.log(pt))))
        # systematic resampling
        cs = np.cumsum(w); cs[-1] = 1.0
        u = (rng.random() + np.arange(N)) / N
        P = P[np.searchsorted(cs, u)].copy()
    return dict(s=np.array(Ls), h=np.array(Lh), ess=np.array(ess), clip=np.array(clips), marg_h=np.array(MG), clip_cost=np.array(ccost))


# ---------------------------------------------------------------- block filters (mean field = singleton blocks)
class BlockFilter:
    """Boyen-Koller filter: exact joint within each block, product across blocks.  Within a block, each site's flip
    rate is averaged exactly over the product of its outside neighbours' site marginals."""

    def __init__(self, W, blocks):
        self.W = W; self.blocks = [list(b) for b in blocks]
        n = W['n']; nb = W['nb']
        self.where = np.zeros(n, np.int64); self.pos = np.zeros(n, np.int64)
        for bi, b in enumerate(self.blocks):
            for j, s in enumerate(b):
                self.where[s] = bi; self.pos[s] = j
        # per block: states, and for each site its in-block / outside neighbour lists
        self.Z = [all_states(len(b)) for b in self.blocks]
        self.inb = []; self.out = []
        for bi, b in enumerate(self.blocks):
            ins, outs = [], []
            for s in b:
                ins.append([self.pos[j] for j in nb[s] if self.where[j] == bi])
                outs.append([j for j in nb[s] if self.where[j] != bi])
            self.inb.append(ins); self.out.append(outs)
        beta = W['beta']; self.tab = []
        for bi, b in enumerate(self.blocks):
            Z = self.Z[bi]; tb = []
            for j in range(len(b)):
                ins = self.inb[bi][j]; outs = self.out[bi][j]; k = len(outs)
                loc_in = Z[:, ins].sum(1) if ins else np.zeros(len(Z))
                combos = all_states(k) if k else np.zeros((1, 0), np.int8)
                dE = 2.0 * Z[:, j][:, None] * (loc_in[:, None] + combos.sum(1)[None, :])
                A = K0 / (1.0 + np.exp(beta * dE))                       # (|Z|, 2^k)
                tb.append((A, np.array(outs, np.int64), (combos > 0), np.arange(len(Z)) ^ (1 << j)))
            self.tab.append(tb)

    def marginals(self, P):
        m = np.zeros(self.W['n'])
        for bi, b in enumerate(self.blocks):
            Zp = (self.Z[bi] > 0).astype(float)
            mb = P[bi] @ Zp
            for j, s in enumerate(b):
                m[s] = mb[j]
        return m

    def deriv(self, P):
        m = self.marginals(P); dP = []
        for bi in range(len(self.blocks)):
            p = P[bi]; d = np.zeros_like(p)
            for A, outs, cpos, flip in self.tab[bi]:
                if len(outs):
                    mo = m[outs]
                    wts = np.prod(np.where(cpos, mo[None, :], 1 - mo[None, :]), axis=1)
                    r = A @ wts
                else:
                    r = A[:, 0]
                f = r * p
                d -= f
                d[flip] += f
            dP.append(d)
        return dP

    def propagate(self, P, t):
        if t <= 0:
            return P
        ns = max(1, int(np.ceil(t / DT_ODE))); h = t / ns
        for _ in range(ns):
            k1 = self.deriv(P)
            k2 = self.deriv([p + 0.5 * h * a for p, a in zip(P, k1)])
            k3 = self.deriv([p + 0.5 * h * a for p, a in zip(P, k2)])
            k4 = self.deriv([p + h * a for p, a in zip(P, k3)])
            P = [p + h / 6 * (a + 2 * b + 2 * c + e) for p, a, b, c, e in zip(P, k1, k2, k3, k4)]
            P = [np.clip(p, 0, None) / np.clip(p, 0, None).sum() for p in P]    # projection / renormalisation
        return P

    def run(self):
        W = self.W; q = W['q']; sens = W['sens']; hid = hidden_sites(W)
        # start: stationary marginals of each block (exact, from the full stationary distribution)
        S = all_states(W['n']); pi = stationary(S, W['nb'], W['beta'])
        P = []
        for bi, b in enumerate(self.blocks):
            code = ((S[:, b] > 0) * (1 << np.arange(len(b)))).sum(1)
            P.append(np.bincount(code, weights=pi, minlength=2 ** len(b)))
        tp = 0.0; Ls, Lh, MG = [], [], []
        for k in range(len(W['t'])):
            P = self.propagate(P, W['t'][k] - tp); tp = W['t'][k]
            y = W['y'][k]; pred = 1.0
            for bi, b in enumerate(self.blocks):
                sb = [j for j, s in enumerate(b) if s in set(sens)]
                if not sb:
                    continue
                yb = np.array([y[list(sens).index(b[j])] for j in sb])
                lik = np.prod(np.where(self.Z[bi][:, sb] == yb[None, :], 1 - q, q), axis=1)
                pb = float(P[bi] @ lik); pred *= pb
                P[bi] = P[bi] * lik / pb
            Ls.append(-np.log(pred))
            mall = self.marginals(P); MG.append(mall); m = mall[hid]; tr = W['truth'][k][hid] > 0
            Lh.append(float(np.mean(-np.log(np.clip(np.where(tr, m, 1 - m), 1e-300, None)))))
        return dict(s=np.array(Ls), h=np.array(Lh), marg=np.array(MG))


def run_meanfield(W):
    return BlockFilter(W, [[i] for i in range(W['n'])]).run()


def run_block(W):
    return BlockFilter(W, blocks_2x2(W['L'])).run()


# ---------------------------------------------------------------- fast block filter (numba), same model
@njit(cache=True)
def _bf_deriv(P, off, size, nsites, site_of, bit_of, ent_block, ent_bit, ent_A, ent_Aoff, ent_k, ent_outs, ent_outoff, m_out, d):
    # marginals per lattice site
    nlat = site_of.shape[0]
    m = m_out
    for s in range(nlat):
        b = site_of[s]; j = bit_of[s]; acc = 0.0
        for z in range(size[b]):
            if (z >> j) & 1:
                acc += P[off[b] + z]
        m[s] = acc
    for i in range(d.shape[0]):
        d[i] = 0.0
    for e in range(ent_block.shape[0]):
        b = ent_block[e]; j = ent_bit[e]; k = ent_k[e]; nc = 1 << k
        for z in range(size[b]):
            r = 0.0
            for c in range(nc):
                w = 1.0
                for t in range(k):
                    mo = m[ent_outs[ent_outoff[e] + t]]
                    w *= mo if (c >> t) & 1 else 1.0 - mo
                r += ent_A[ent_Aoff[e] + z * nc + c] * w
            f = r * P[off[b] + z]
            d[off[b] + z] -= f
            d[off[b] + (z ^ (1 << j))] += f


@njit(cache=True)
def _bf_propagate(P, t, dt, off, size, site_of, bit_of, ent_block, ent_bit, ent_A, ent_Aoff, ent_k, ent_outs, ent_outoff):
    if t <= 0:
        return P
    ns = max(1, int(np.ceil(t / dt))); h = t / ns
    nlat = site_of.shape[0]; m = np.zeros(nlat)
    k1 = np.zeros_like(P); k2 = np.zeros_like(P); k3 = np.zeros_like(P); k4 = np.zeros_like(P)
    nb_ = off.shape[0]
    for _ in range(ns):
        _bf_deriv(P, off, size, 0, site_of, bit_of, ent_block, ent_bit, ent_A, ent_Aoff, ent_k, ent_outs, ent_outoff, m, k1)
        _bf_deriv(P + 0.5 * h * k1, off, size, 0, site_of, bit_of, ent_block, ent_bit, ent_A, ent_Aoff, ent_k, ent_outs, ent_outoff, m, k2)
        _bf_deriv(P + 0.5 * h * k2, off, size, 0, site_of, bit_of, ent_block, ent_bit, ent_A, ent_Aoff, ent_k, ent_outs, ent_outoff, m, k3)
        _bf_deriv(P + h * k3, off, size, 0, site_of, bit_of, ent_block, ent_bit, ent_A, ent_Aoff, ent_k, ent_outs, ent_outoff, m, k4)
        P = P + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        for b in range(nb_):
            tot = 0.0
            for z in range(size[b]):
                if P[off[b] + z] < 0:
                    P[off[b] + z] = 0.0
                tot += P[off[b] + z]
            for z in range(size[b]):
                P[off[b] + z] /= tot
    return P


class FastBlockFilter(BlockFilter):
    """Same model and steps as BlockFilter; propagation compiled with numba (results agree to rounding)."""

    def __init__(self, W, blocks):
        super().__init__(W, blocks)
        sizes = [2 ** len(b) for b in self.blocks]
        self.off = np.cumsum([0] + sizes[:-1]).astype(np.int64); self.size = np.array(sizes, np.int64)
        eb, ej, eA, eAo, ek, eo, eoo = [], [], [], [], [], [], []
        ao = 0; oo = 0
        for bi in range(len(self.blocks)):
            for j, (A, outs, cpos, flip) in enumerate(self.tab[bi]):
                # all_states(k) row c has spin t = +1 iff bit t of c is 1 -> matches (c >> t) & 1 in _bf_deriv
                eb.append(bi); ej.append(j); eA.append(A.ravel()); eAo.append(ao); ao += A.size
                ek.append(len(outs)); eo.append(outs); eoo.append(oo); oo += len(outs)
        self.ent = (np.array(eb, np.int64), np.array(ej, np.int64), np.concatenate(eA).astype(np.float64), np.array(eAo, np.int64),
                    np.array(ek, np.int64), np.concatenate(eo).astype(np.int64) if oo else np.zeros(0, np.int64), np.array(eoo, np.int64))

    def propagate(self, P, t):
        flat = np.concatenate(P)
        flat = _bf_propagate(flat, t, DT_ODE, self.off, self.size, self.where, self.pos, *self.ent)
        return [flat[o:o + s].copy() for o, s in zip(self.off, self.size)]


def run_meanfield_fast(W):
    return FastBlockFilter(W, [[i] for i in range(W['n'])]).run()


def run_block_fast(W):
    return FastBlockFilter(W, blocks_2x2(W['L'])).run()
