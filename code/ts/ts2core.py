"""TS2 samplers with the unified operation-counting rules of PLAN_TS2.md v3, section 5.

ops[0] multiply-adds, ops[1] random numbers, ops[2] comparisons, ops[3] exp/log, ops[4] memory reads/writes.
Differences from ts1core / ts1methods (kept unchanged for TS1 reproducibility):
- every heat-bath update counts the reads of its neighbours' states and the write of its own state;
- Swendsen-Wang union-find counts every pointer step of find (with path halving) and its writes;
- P-sand: warm chain sandwiched by bounding chains started at all-0 / all-1 (forward coupling);
- SMC move step with k sweeps.
"""
import numpy as np
from numba import njit
from ts1core import sigmoid


@njit(cache=True)
def sweep2(x, H, J, ptr, idx, order, U, ops):
    """Colour-ordered heat-bath sweep with given uniforms U (monotone for J>0)."""
    for k in range(order.shape[0]):
        e = order[k]
        f = H[e]
        for q in range(ptr[e], ptr[e + 1]):
            f += J * x[idx[q]]
        d = ptr[e + 1] - ptr[e]
        ops[0] += d
        ops[4] += d + 1          # neighbour reads + own write
        ops[3] += 1
        ops[2] += 1
        x[e] = 1 if U[e] < sigmoid(f) else 0


@njit(cache=True)
def gibbs_k2(x, H, J, ptr, idx, order, k, ops):
    E = x.shape[0]
    for _ in range(k):
        U = np.random.random(E)
        ops[1] += E
        sweep2(x, H, J, ptr, idx, order, U, ops)


@njit(cache=True)
def cftp2(H, J, ptr, idx, order, ops):
    """Monotone CFTP (Propp & Wilson 1996), same algorithm as ts1core.cftp, unified counting."""
    E = H.shape[0]
    T = 1
    Ublk = np.random.random((1, E))
    ops[1] += E
    while True:
        lo = np.zeros(E, dtype=np.int8)
        hi = np.ones(E, dtype=np.int8)
        for t in range(T):
            sweep2(lo, H, J, ptr, idx, order, Ublk[t], ops)
            sweep2(hi, H, J, ptr, idx, order, Ublk[t], ops)
            ops[4] += E                      # read of the stored uniforms for this time step
        same = True
        for e in range(E):
            ops[2] += 1
            ops[4] += 2
            if lo[e] != hi[e]:
                same = False
                break
        if same:
            return lo, T
        newU = np.random.random((T, E))
        ops[1] += T * E
        Ublk = np.concatenate((newU, Ublk))
        ops[4] += 2 * T * E
        T *= 2


@njit(cache=True)
def sand(x, H, J, ptr, idx, order, ops):
    """P-sand: advance the warm chain x together with bounding chains from all-0 and all-1 using the
    same uniforms, until the bounds meet (then x equals them by monotonicity). Forward coupling:
    not an exact sampler. Returns the number of sweeps."""
    E = x.shape[0]
    lo = np.zeros(E, dtype=np.int8)
    hi = np.ones(E, dtype=np.int8)
    ops[4] += 2 * E
    s = 0
    while True:
        U = np.random.random(E)
        ops[1] += E
        sweep2(x, H, J, ptr, idx, order, U, ops)
        sweep2(lo, H, J, ptr, idx, order, U, ops)
        sweep2(hi, H, J, ptr, idx, order, U, ops)
        s += 1
        same = True
        for e in range(E):
            ops[2] += 1
            ops[4] += 2
            if lo[e] != hi[e]:
                same = False
                break
        if same:
            return s


@njit(cache=True)
def _find2(par, i, ops):
    while par[i] != i:
        par[i] = par[par[i]]          # path halving
        ops[4] += 3                   # two reads + one write
        ops[2] += 1
        i = par[i]
    ops[4] += 1
    ops[2] += 1
    return i


@njit(cache=True)
def sw_sweep2(x, H, J, pairs, deg, ops):
    """Swendsen-Wang update of the {0,1} Ising posterior (spins s=2x-1, K=J/4, field b=H/2+J*deg/4)."""
    E = x.shape[0]
    K = J / 4.0
    pb = 1.0 - np.exp(-2.0 * K)
    ops[3] += 1
    par = np.arange(E)
    ops[4] += E
    for k in range(pairs.shape[0]):
        e = pairs[k, 0]
        f = pairs[k, 1]
        ops[4] += 2
        ops[2] += 1
        if x[e] == x[f]:
            ops[1] += 1
            ops[2] += 1
            if np.random.random() < pb:
                re = _find2(par, e, ops)
                rf = _find2(par, f, ops)
                ops[2] += 1
                if re != rf:
                    par[re] = rf
                    ops[4] += 1
    bsum = np.zeros(E)
    for e in range(E):
        r = _find2(par, e, ops)
        bsum[r] += H[e] / 2.0 + J * deg[e] / 4.0
        ops[0] += 2
        ops[4] += 2
    val = -np.ones(E, dtype=np.int8)
    for e in range(E):
        r = _find2(par, e, ops)
        ops[2] += 1
        ops[4] += 1
        if val[r] < 0:
            ops[1] += 1
            ops[3] += 1
            ops[2] += 1
            val[r] = 1 if np.random.random() < sigmoid(2.0 * bsum[r]) else 0
            ops[4] += 1
        x[e] = val[r]
        ops[4] += 1


@njit(cache=True)
def mean_field2(q, H, J, ptr, idx, order, ops, tol=1e-6, maxit=1000):
    """Mean-field fixed point (sequential, colour order), unified counting."""
    for it in range(maxit):
        dmax = 0.0
        for k in range(order.shape[0]):
            e = order[k]
            f = H[e]
            for r in range(ptr[e], ptr[e + 1]):
                f += J * q[idx[r]]
            d = ptr[e + 1] - ptr[e]
            ops[0] += d
            ops[4] += d + 1
            ops[3] += 1
            nq = sigmoid(f)
            ops[2] += 1
            if abs(nq - q[e]) > dmax:
                dmax = abs(nq - q[e])
            q[e] = nq
        ops[2] += 1
        if dmax < tol:
            break


@njit(cache=True)
def nb_seed(s):
    """Seed numba's own generator (np.random.seed from Python does not reach jitted code)."""
    np.random.seed(s)


@njit(cache=True)
def gibbs_event(x, H, J, ptr, idx, seeds, ops):
    """Event-driven heat-bath Gibbs (TS4 variable-budget variant). The edges whose field changed (seeds) are
    resampled; every edge that flips puts its not-yet-visited neighbours in the queue. Each edge is resampled at
    most once per call, so the number of updates per day is set by the chain's own flips, with no threshold."""
    E = x.shape[0]
    done = np.zeros(E, dtype=np.bool_)
    q = np.empty(E, dtype=np.int64)
    qt = 0
    for i in range(seeds.shape[0]):
        e = seeds[i]
        ops[2] += 1
        if not done[e]:
            done[e] = True
            q[qt] = e
            qt += 1
            ops[4] += 1
    qh = 0
    while qh < qt:
        e = q[qh]
        qh += 1
        f = H[e]
        for p in range(ptr[e], ptr[e + 1]):
            f += J * x[idx[p]]
        d = ptr[e + 1] - ptr[e]
        ops[0] += d
        ops[4] += d + 1
        ops[3] += 1
        ops[2] += 1
        ops[1] += 1
        new = 1 if np.random.random() < sigmoid(f) else 0
        if new != x[e]:
            x[e] = new
            for p in range(ptr[e], ptr[e + 1]):
                nb = idx[p]
                ops[2] += 1
                ops[4] += 1
                if not done[nb]:
                    done[nb] = True
                    q[qt] = nb
                    qt += 1
                    ops[4] += 1
    return qh
