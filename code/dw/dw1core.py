"""DW1 core: a road grid whose binary congestion keeps being resampled by prior-invariant
Glauber dynamics (continuous time: Poisson(rho*E) single-edge heat-bath events per day),
observed only on traversed edges, with Thompson sampling. Plan: sims/dw/PLAN_DW1.md (v2).

Re-uses the TS1-TS4 grid, prior, observation model and colour-ordered heat-bath sweep.
State-space helpers here are for the 3x3 grid (E=12, 4096 states), where exact filtering is possible.

Operation counters (same slots as ts2core): ops[0] multiply-adds, ops[1] random numbers,
ops[2] comparisons, ops[3] exp/log/sigmoid, ops[4] memory reads/writes of state.
"""
import os, sys
import numpy as np
from numba import njit
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ts'))
from ts1core import make_grid, dijkstra_path, enumerate_states, pair_list, sigmoid, obs_field  # noqa: F401
from ts2core import sweep2, gibbs_k2, nb_seed  # noqa: F401

SNR = {'hi': (1.0, 0.5), 'lo': (0.3, 1.5), 'mid': (0.5, 1.0)}   # same as TS1-TS4
TARGET_MARGINAL = 0.3                                            # same as TS1-TS4


# ------------------------------------------------------------------ prior
def prior_h_exact(g, J, target=TARGET_MARGINAL):
    """Uniform field h giving mean prior marginal = target (exact enumeration; small graphs)."""
    X = enumerate_states(g['E']).astype(np.float64)
    P = pair_list(g)
    pair = (X[:, P[:, 0]] * X[:, P[:, 1]]).sum(1)
    lo, hi = -8.0, 4.0
    for _ in range(60):
        h = (lo + hi) / 2
        lp = h * X.sum(1) + J * pair
        p = np.exp(lp - lp.max()); p /= p.sum()
        if (p @ X).mean() > target:
            hi = h
        else:
            lo = h
    return (lo + hi) / 2


class StateSpace:
    """Exact objects on all 2^E states (E=12 -> 4096)."""

    def __init__(self, g, h, J):
        E = g['E']
        self.E, self.h, self.J = E, h, J
        self.X = enumerate_states(E)                       # S x E int8
        self.Xf = self.X.astype(np.float64)
        self.S = self.X.shape[0]
        self.pairs = pair_list(g)
        self.pairsum = (self.Xf[:, self.pairs[:, 0]] * self.Xf[:, self.pairs[:, 1]]).sum(1)
        ptr, idx = g['ptr'], g['idx']
        self.nbrs = [idx[ptr[e]:ptr[e + 1]] for e in range(E)]
        s = np.arange(self.S, dtype=np.int64)
        self.i0 = np.stack([s[((s >> e) & 1) == 0] for e in range(E)])        # E x S/2
        self.i1 = self.i0 | (np.int64(1) << np.arange(E, dtype=np.int64))[:, None]
        self.nsum = np.stack([self.Xf[:, self.nbrs[e]].sum(1) for e in range(E)])  # E x S
        self.prior = self.ising(np.full(E, h))
        self.q = self.prior @ self.Xf                     # exact prior marginals per edge
        # prior heat-bath probabilities at the i0 states (neighbour sums equal at i0 and i1)
        self.c_prior = np.stack([1.0 / (1.0 + np.exp(-(h + J * self.nsum[e][self.i0[e]])))
                                 for e in range(E)])
        self.order = g['order']

    def ising(self, Hfull):
        lp = self.Xf @ Hfull + self.J * self.pairsum
        p = np.exp(lp - lp.max())
        return p / p.sum()

    def apply_K(self, p):
        return apply_K_nb(p, self.i0, self.i1, self.c_prior)

    def predict(self, p, rho):
        """exp(rho*E*(K-I)) p by uniformisation; truncation when the Poisson tail < 1e-13."""
        lam = rho * self.E
        if lam == 0.0:
            return p.copy()
        w = np.exp(-lam)
        acc = w * p
        v = p
        cum = w
        n = 0
        while 1.0 - cum > 1e-13:
            n += 1
            v = self.apply_K(v)
            w = w * lam / n
            acc = acc + w * v
            cum += w
            if n > 400:
                break
        return acc / acc.sum()

    def sweep_law(self, nu, Hfull, k):
        """Law of a chain after k colour-ordered heat-bath sweeps on pi(Hfull, J), starting from law nu."""
        return sweep_law_nb(nu.copy(), Hfull, self.J, self.order, self.i0, self.i1, self.nsum, k)

    def loglik(self, on, dH):
        return self.Xf[:, on] @ dH

    def marg(self, p):
        return p @ self.Xf

    def paircov(self, p):
        m = p @ self.Xf
        exy = p @ (self.Xf[:, self.pairs[:, 0]] * self.Xf[:, self.pairs[:, 1]])
        return exy - m[self.pairs[:, 0]] * m[self.pairs[:, 1]]

    def law_of_product(self, pm):
        lp = self.Xf @ np.log(np.clip(pm, 1e-300, 1)) + (1 - self.Xf) @ np.log(np.clip(1 - pm, 1e-300, 1))
        p = np.exp(lp - lp.max())
        return p / p.sum()

    def law_of_samples(self, xs, w=None):
        code = (xs.astype(np.int64) << np.arange(self.E, dtype=np.int64)).sum(1)
        p = np.bincount(code, weights=w, minlength=self.S).astype(np.float64)
        return p / p.sum()


@njit(cache=True)
def apply_K_nb(p, i0, i1, c):
    E = i0.shape[0]
    out = np.zeros_like(p)
    for e in range(E):
        for j in range(i0.shape[1]):
            a = i0[e, j]
            b = i1[e, j]
            tot = p[a] + p[b]
            out[b] += tot * c[e, j]
            out[a] += tot * (1.0 - c[e, j])
    return out / E


@njit(cache=True)
def sweep_law_nb(nu, Hfull, J, order, i0, i1, nsum, k):
    # neighbour sums take few integer values: tabulate sigmoid(H_e + J*s) once per call
    E = i0.shape[0]
    smax = 0
    for e in range(E):
        for j in range(i0.shape[1]):
            v = int(nsum[e, i0[e, j]])
            if v > smax:
                smax = v
    ctab = np.empty((E, smax + 1))
    for e in range(E):
        for v in range(smax + 1):
            ctab[e, v] = sigmoid(Hfull[e] + J * v)
    for _ in range(k):
        for kk in range(order.shape[0]):
            e = order[kk]
            for j in range(i0.shape[1]):
                a = i0[e, j]
                b = i1[e, j]
                tot = nu[a] + nu[b]
                c = ctab[e, int(nsum[e, a])]
                nu[b] = tot * c
                nu[a] = tot * (1.0 - c)
    return nu


# ------------------------------------------------------------------ world and particle dynamics
@njit(cache=True)
def glauber_events(x, nev, edges_u, h, J, ptr, idx, ops):
    """Apply nev single-edge prior heat-bath events; edges_u[i] = (edge index, uniform) supplied."""
    for i in range(nev):
        e = int(edges_u[i, 0])
        f = h
        for q in range(ptr[e], ptr[e + 1]):
            f += J * x[idx[q]]
        d = ptr[e + 1] - ptr[e]
        ops[0] += d; ops[4] += d + 1; ops[3] += 1; ops[2] += 1
        x[e] = 1 if edges_u[i, 1] < sigmoid(f) else 0


@njit(cache=True)
def glauber_random(x, lam, h, J, ptr, idx, ops):
    """Poisson(lam) events with numba's own generator (for particles / WG-p chains)."""
    E = x.shape[0]
    nev = np.random.poisson(lam)
    ops[1] += 1
    for i in range(nev):
        e = np.random.randint(E)
        u = np.random.random()
        ops[1] += 2
        f = h
        for q in range(ptr[e], ptr[e + 1]):
            f += J * x[idx[q]]
        d = ptr[e + 1] - ptr[e]
        ops[0] += d; ops[4] += d + 1; ops[3] += 1; ops[2] += 1
        x[e] = 1 if u < sigmoid(f) else 0
    return nev


def make_world(g, h, J, rho, T, x0, rs_world):
    """True congestion x_t for t=0..T-1 (x_0 given; events happen at the start of days 1..T-1)."""
    E = g['E']
    xs = np.zeros((T, E), np.int8)
    x = x0.copy()
    xs[0] = x
    ops = np.zeros(5, np.int64)
    nflip = 0
    for t in range(1, T):
        nev = rs_world.poisson(rho * E)
        eu = np.empty((nev, 2))
        eu[:, 0] = rs_world.randint(0, E, nev)
        eu[:, 1] = rs_world.random_sample(nev)
        glauber_events(x, nev, eu, h, J, g['ptr'], g['idx'], ops)
        nflip += int((x != xs[t - 1]).sum())
        xs[t] = x
    return xs, nflip


# ------------------------------------------------------------------ factored filter (Choi et al. 2026, Poisson-ised)
class FactoredFilter:
    """Product-form filter. Prediction: dp_e/dt = rho * (phi_e(p) - p_e) over one day,
    phi_e(p) = E_{prod}[sigmoid(h + J * sum_{f in N(e)} x_f)] by exact enumeration of the 2^deg
    neighbour configurations (meanfield=True uses sigmoid(h + J * sum p_f) instead).
    Integration: classical RK4 with nsteps steps per day (step-halving check in dw1_checks.py)."""

    def __init__(self, g, h, J, q0, meanfield=False, nsteps=8):
        self.E, self.h, self.J = g['E'], h, J
        ptr, idx = g['ptr'], g['idx']
        self.nb = [idx[ptr[e]:ptr[e + 1]] for e in range(self.E)]
        self.cfg = []
        for e in range(self.E):
            d = len(self.nb[e])
            c = ((np.arange(2 ** d)[:, None] >> np.arange(d)) & 1).astype(np.float64)
            self.cfg.append((c, 1.0 / (1.0 + np.exp(-(h + J * c.sum(1))))))
        self.p = q0.copy()
        self.meanfield = meanfield
        self.nsteps = nsteps
        self.ops = np.zeros(5, np.int64)

    def phi(self, p):
        out = np.empty(self.E)
        for e in range(self.E):
            pn = p[self.nb[e]]
            if self.meanfield:
                out[e] = 1.0 / (1.0 + np.exp(-(self.h + self.J * pn.sum())))
                self.ops[0] += len(pn); self.ops[3] += 1
            else:
                c, s = self.cfg[e]
                w = np.prod(np.where(c > 0, pn, 1 - pn), axis=1)
                out[e] = w @ s
                self.ops[0] += c.shape[0] * (c.shape[1] + 1)
        return out

    def predict(self, rho):
        if rho == 0.0:
            return
        dt = 1.0 / self.nsteps
        p = self.p
        for _ in range(self.nsteps):
            k1 = rho * (self.phi(p) - p)
            k2 = rho * (self.phi(p + 0.5 * dt * k1) - (p + 0.5 * dt * k1))
            k3 = rho * (self.phi(p + 0.5 * dt * k2) - (p + 0.5 * dt * k2))
            k4 = rho * (self.phi(p + dt * k3) - (p + dt * k3))
            p = p + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            self.ops[0] += 4 * self.E * 3
        self.p = np.clip(p, 1e-12, 1 - 1e-12)

    def sample(self, rng):
        self.ops[1] += self.E; self.ops[2] += self.E
        return (rng.random_sample(self.E) < self.p).astype(np.int8)

    def update(self, on, dH):
        l = np.exp(np.clip(dH, -700, 700))
        pe = self.p[on]
        self.p[on] = l * pe / (1 - pe + l * pe)
        self.ops[3] += len(on); self.ops[0] += 3 * len(on)


# ------------------------------------------------------------------ field prediction for WG
def predict_field_refresh(D, q, gam):
    """Independent-refresh approximation (exact for J=0): with prob gam the edge is untouched,
    otherwise it is redrawn from its prior marginal q. D = field difference from the prior field."""
    if gam == 1.0:
        return D.copy()
    lq = np.log(q / (1 - q))
    z = np.clip(lq + D, -700, 700)
    p = 1.0 / (1.0 + np.exp(-z))
    p2 = gam * p + (1 - gam) * q
    p2 = np.clip(p2, 1e-15, 1 - 1e-15)
    return np.log(p2 / (1 - p2)) - lq
