"""TS1 methods other than the basic heat-bath samplers (see ts1core.py).
All return a sampled (or estimated) congestion vector; operation counts go to ops[0..4]."""
import numpy as np
from numba import njit
from ts1core import sigmoid, sweep


# ---------------------------------------------------------------- Swendsen-Wang with external field
@njit(cache=True)
def _find(par, i):
    while par[i] != i:
        par[i] = par[par[i]]
        i = par[i]
    return i


@njit(cache=True)
def sw_sweep(x, H, J, pairs, deg, ops):
    """One Swendsen-Wang update of the {0,1} Ising posterior (spins s=2x-1, K=J/4,
    field b=H/2+J*deg/4). Bonds between equal neighbours with prob 1-exp(-2K); each
    cluster is set to +1 with prob sigmoid(2*sum b)."""
    E = x.shape[0]
    K = J / 4.0
    pb = 1.0 - np.exp(-2.0 * K)
    ops[3] += 1
    par = np.arange(E)
    for k in range(pairs.shape[0]):
        e = pairs[k, 0]
        f = pairs[k, 1]
        ops[2] += 1
        if x[e] == x[f]:
            ops[1] += 1
            ops[2] += 1
            if np.random.random() < pb:
                re = _find(par, e)
                rf = _find(par, f)
                ops[4] += 2
                if re != rf:
                    par[re] = rf
    bsum = np.zeros(E)
    for e in range(E):
        r = _find(par, e)
        bsum[r] += H[e] / 2.0 + J * deg[e] / 4.0
        ops[0] += 1
        ops[4] += 1
    val = -np.ones(E, dtype=np.int8)
    for e in range(E):
        r = _find(par, e)
        if val[r] < 0:
            ops[1] += 1
            ops[3] += 1
            ops[2] += 1
            val[r] = 1 if np.random.random() < sigmoid(2.0 * bsum[r]) else 0
        x[e] = val[r]


# ---------------------------------------------------------------- graph cut (Edmonds-Karp) for perturb-and-MAP
@njit(cache=True)
def map_graphcut(c, J, pairs, ops):
    """Minimise sum_e c_e x_e + sum_{(e,f)} J x_e (1 - x_f) (submodular, J>0) by max-flow.
    Source side = x=1. Returns x."""
    E = c.shape[0]
    S = E
    T = E + 1
    V = E + 2
    P = pairs.shape[0]
    # arcs: for each pair e->f cap J (+ reverse 0), for each e: s->e cap max(-c,0), e->t cap max(c,0)
    narc = 2 * P + 4 * E
    head = np.empty(narc, dtype=np.int64)
    cap = np.empty(narc)
    nxt = np.empty(narc, dtype=np.int64)
    first = -np.ones(V, dtype=np.int64)
    m = 0
    for k in range(P):
        for (u, v, cp) in ((pairs[k, 0], pairs[k, 1], J), (pairs[k, 1], pairs[k, 0], 0.0)):
            head[m] = v; cap[m] = cp; nxt[m] = first[u]; first[u] = m; m += 1
    for e in range(E):
        cs = -c[e] if c[e] < 0 else 0.0
        ct = c[e] if c[e] > 0 else 0.0
        head[m] = e; cap[m] = cs; nxt[m] = first[S]; first[S] = m; m += 1
        head[m] = S; cap[m] = 0.0; nxt[m] = first[e]; first[e] = m; m += 1
        head[m] = T; cap[m] = ct; nxt[m] = first[e]; first[e] = m; m += 1
        head[m] = e; cap[m] = 0.0; nxt[m] = first[T]; first[T] = m; m += 1
    prev = np.empty(V, dtype=np.int64)
    q = np.empty(V, dtype=np.int64)
    while True:
        for v in range(V):
            prev[v] = -1
        qh = 0; qt = 0
        q[qt] = S; qt += 1
        prev[S] = -2
        found = False
        while qh < qt and not found:
            u = q[qh]; qh += 1
            a = first[u]
            while a != -1:
                ops[2] += 1
                v = head[a]
                if prev[v] == -1 and cap[a] > 1e-12:
                    prev[v] = a
                    if v == T:
                        found = True
                        break
                    q[qt] = v; qt += 1
                a = nxt[a]
        if not found:
            break
        # bottleneck
        f = 1e300
        v = T
        while v != S:
            a = prev[v]
            if cap[a] < f:
                f = cap[a]
            v = head[a ^ 1]
            ops[2] += 1
        v = T
        while v != S:
            a = prev[v]
            cap[a] -= f
            cap[a ^ 1] += f
            ops[0] += 2
            v = head[a ^ 1]
    # reachable from S in residual graph -> x=1
    x = np.zeros(E, dtype=np.int8)
    for v in range(V):
        prev[v] = -1
    qh = 0; qt = 0
    q[qt] = S; qt += 1; prev[S] = -2
    while qh < qt:
        u = q[qh]; qh += 1
        a = first[u]
        while a != -1:
            v = head[a]
            ops[2] += 1
            if prev[v] == -1 and cap[a] > 1e-12:
                prev[v] = a
                q[qt] = v; qt += 1
            a = nxt[a]
    for e in range(E):
        if prev[e] != -1:
            x[e] = 1
    return x


@njit(cache=True)
def pm_costs(H, J, pairs, gam):
    """Unary costs c for maximising sum (H+gam) x + J sum x x' via the decomposition
    x_e x_f = x_e - x_e(1-x_f) (arc e->f, first index of the pair)."""
    c = -(H + gam)
    for k in range(pairs.shape[0]):
        c[pairs[k, 0]] -= J
    return c


# ---------------------------------------------------------------- mean field
@njit(cache=True)
def mean_field(q, H, J, ptr, idx, order, ops, tol=1e-6, maxit=1000):
    for it in range(maxit):
        dmax = 0.0
        for k in range(order.shape[0]):
            e = order[k]
            f = H[e]
            for r in range(ptr[e], ptr[e + 1]):
                f += J * q[idx[r]]
            ops[0] += ptr[e + 1] - ptr[e]
            ops[3] += 1
            nv = sigmoid(f)
            d = abs(nv - q[e])
            ops[2] += 1
            if d > dmax:
                dmax = d
            q[e] = nv
        if dmax < tol:
            return it + 1
    return maxit
