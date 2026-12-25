"""TS1 core: road grid with binary congested edges, Ising prior on the line graph,
Gaussian travel-time observations on traversed edges, and samplers built from
p-bit-style (stochastic binary heat-bath) updates.

x_e in {0,1}; prior P(x) ~ exp(sum_e h x_e + J sum_{e~e'} x_e x_e'), e~e' share a node.
Observation y_e = t0_e (1 + a x_e) + N(0, s^2); posterior field H_e = h + sum dH.
Operation counters: OPS[0]=multiply-adds, OPS[1]=random numbers, OPS[2]=comparisons,
OPS[3]=exp/log, OPS[4]=memory reads/writes of state (counted where noted).
"""
import numpy as np
import networkx as nx
from numba import njit


# ---------------------------------------------------------------- graph
def make_grid(n):
    """n x n nodes. Returns dict with edges, line-graph CSR, colouring, node adjacency."""
    def nid(i, j):
        return i * n + j
    edges = []
    for i in range(n):
        for j in range(n):
            if j + 1 < n:
                edges.append((nid(i, j), nid(i, j + 1)))
            if i + 1 < n:
                edges.append((nid(i, j), nid(i + 1, j)))
    edges = np.array(edges, dtype=np.int64)
    E = len(edges)
    inc = [[] for _ in range(n * n)]
    for e, (u, v) in enumerate(edges):
        inc[u].append(e)
        inc[v].append(e)
    nbrs = [set() for _ in range(E)]
    for lst in inc:
        for a in lst:
            for b in lst:
                if a != b:
                    nbrs[a].add(b)
    ptr = np.zeros(E + 1, dtype=np.int64)
    idx = []
    for e in range(E):
        s = sorted(nbrs[e])
        idx.extend(s)
        ptr[e + 1] = ptr[e] + len(s)
    idx = np.array(idx, dtype=np.int64)
    # colouring of the line graph (independent sets) by a standard greedy algorithm
    G = nx.Graph()
    G.add_nodes_from(range(E))
    for e in range(E):
        for f in nbrs[e]:
            G.add_edge(e, f)
    col = nx.coloring.greedy_color(G, strategy='largest_first')
    ncol = max(col.values()) + 1
    order = np.array(sorted(range(E), key=lambda e: (col[e], e)), dtype=np.int64)
    cptr = np.zeros(ncol + 1, dtype=np.int64)
    for c in range(ncol):
        cptr[c + 1] = cptr[c] + sum(1 for e in range(E) if col[e] == c)
    # node adjacency for Dijkstra
    aptr = np.zeros(n * n + 1, dtype=np.int64)
    anode, aedge = [], []
    for u in range(n * n):
        for e in inc[u]:
            v = edges[e, 0] if edges[e, 1] == u else edges[e, 1]
            anode.append(v)
            aedge.append(e)
        aptr[u + 1] = aptr[u] + len(inc[u])
    return dict(n=n, E=E, edges=edges, ptr=ptr, idx=idx, order=order, cptr=cptr,
                ncol=ncol, aptr=aptr, anode=np.array(anode, dtype=np.int64),
                aedge=np.array(aedge, dtype=np.int64), src=0, dst=n * n - 1)


# ---------------------------------------------------------------- shortest path
@njit(cache=True)
def dijkstra_path(w, aptr, anode, aedge, src, dst, V):
    """Shortest path by edge weights w (>0). Returns 0/1 mask over edges."""
    INF = 1e300
    dist = np.full(V, INF)
    prev_e = -np.ones(V, dtype=np.int64)
    done = np.zeros(V, dtype=np.bool_)
    dist[src] = 0.0
    for _ in range(V):
        u = -1
        best = INF
        for v in range(V):
            if not done[v] and dist[v] < best:
                best = dist[v]
                u = v
        if u == -1 or u == dst:
            break
        done[u] = True
        for k in range(aptr[u], aptr[u + 1]):
            v = anode[k]
            nd = dist[u] + w[aedge[k]]
            if nd < dist[v] - 1e-12 or (abs(nd - dist[v]) <= 1e-12 and aedge[k] < prev_e[v]):
                dist[v] = nd
                prev_e[v] = aedge[k]
    mask = np.zeros(w.shape[0], dtype=np.int8)
    v = dst
    while v != src:
        e = prev_e[v]
        mask[e] = 1
        # move to the other endpoint
        v = anode_other(e, v, aptr, anode, aedge)
    return mask


@njit(cache=True)
def anode_other(e, v, aptr, anode, aedge):
    for k in range(aptr[v], aptr[v + 1]):
        if aedge[k] == e:
            return anode[k]
    return -1


# ---------------------------------------------------------------- heat-bath updates
@njit(cache=True)
def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + np.exp(-z))
    ez = np.exp(z)
    return ez / (1.0 + ez)


@njit(cache=True)
def sweep(x, H, J, ptr, idx, order, U, ops):
    """One colour-ordered heat-bath sweep using uniforms U[e] (given). Monotone in x for J>0."""
    for k in range(order.shape[0]):
        e = order[k]
        f = H[e]
        for q in range(ptr[e], ptr[e + 1]):
            f += J * x[idx[q]]
        ops[0] += ptr[e + 1] - ptr[e]
        ops[3] += 1
        ops[2] += 1
        x[e] = 1 if U[e] < sigmoid(f) else 0


@njit(cache=True)
def gibbs_k(x, H, J, ptr, idx, order, k, ops):
    E = x.shape[0]
    for _ in range(k):
        U = np.random.random(E)
        ops[1] += E
        sweep(x, H, J, ptr, idx, order, U, ops)


@njit(cache=True)
def cftp(H, J, ptr, idx, order, ops):
    """Monotone coupling from the past (Propp & Wilson 1996). Returns (sample, T_used, sweeps_run).
    Uniform blocks are stored for times -T..-1 and reused when the window doubles."""
    E = H.shape[0]
    T = 1
    Ublk = np.random.random((1, E))
    ops[1] += E
    total = 0
    while True:
        lo = np.zeros(E, dtype=np.int8)
        hi = np.ones(E, dtype=np.int8)
        for t in range(T):          # row 0 is the oldest time -T, row T-1 is time -1
            sweep(lo, H, J, ptr, idx, order, Ublk[t], ops)
            sweep(hi, H, J, ptr, idx, order, Ublk[t], ops)
            total += 2
        same = True
        for e in range(E):
            ops[2] += 1
            if lo[e] != hi[e]:
                same = False
                break
        if same:
            return lo, T, total
        newU = np.random.random((T, E))   # fresh randomness for the older half
        ops[1] += T * E
        Ublk = np.concatenate((newU, Ublk))
        ops[4] += 2 * T * E                # copy of stored uniforms
        T *= 2


# ---------------------------------------------------------------- exact posterior (small graphs)
def enumerate_states(E):
    s = np.arange(2 ** E, dtype=np.int64)
    X = ((s[:, None] >> np.arange(E)) & 1).astype(np.int8)
    return X


def pair_list(g):
    ptr, idx = g['ptr'], g['idx']
    P = []
    for e in range(g['E']):
        for q in range(ptr[e], ptr[e + 1]):
            f = idx[q]
            if f > e:
                P.append((e, f))
    return np.array(P, dtype=np.int64)


def exact_logp(X, pairs, H, J):
    lp = X @ H + J * (X[:, pairs[:, 0]] * X[:, pairs[:, 1]]).sum(1)
    lp = lp - lp.max()
    p = np.exp(lp)
    return p / p.sum()


# ---------------------------------------------------------------- observation model
@njit(cache=True)
def obs_field(y, t0, a, s):
    """dH = log p(y|x=1) - log p(y|x=0) for Gaussian noise."""
    m0 = t0
    m1 = t0 * (1.0 + a)
    return ((y - m0) ** 2 - (y - m1) ** 2) / (2.0 * s * s)


# ---------------------------------------------------------------- exact TS by column transfer (junction tree on the grid's line graph)
def column_maps(g):
    n = g['n']
    edges = g['edges']
    pos = {}
    for e, (u, v) in enumerate(edges):
        pos[(int(u), int(v))] = e
    hedge = -np.ones((n, n - 1), dtype=np.int64)
    vedge = -np.ones((n - 1, n), dtype=np.int64)
    for i in range(n):
        for j in range(n - 1):
            hedge[i, j] = pos[(i * n + j, i * n + j + 1)]
    for i in range(n - 1):
        for j in range(n):
            vedge[i, j] = pos[(i * n + j, (i + 1) * n + j)]
    return hedge, vedge


def _lse2(a, b):
    m = np.maximum(a, b)
    return m + np.log(np.exp(a - m) + np.exp(b - m))


class ColumnJT:
    """Exact posterior (log Z, marginals, exact samples) for the Ising posterior on the line graph
    of an n x n grid, by a transfer over columns. State per cut = n horizontal edges (2^n)."""

    def __init__(self, g):
        self.g = g
        n = g['n']
        self.n = n
        self.hedge, self.vedge = column_maps(g)
        B = 1 << n
        bits = ((np.arange(B)[:, None] >> np.arange(n)) & 1).astype(np.float64)
        self.bits = bits
        self.B = B
        # op count per round (analytic): per column, for each (L,R) pair: n-1 chain steps x 4 adds + 2 lse
        self.ops_per_round = None

    def _w(self, H, J, j):
        n, B, bits = self.n, self.B, self.bits
        hasL = j > 0
        hasR = j < n - 1
        nL = B if hasL else 1
        nR = B if hasR else 1
        Lb = bits[:nL] if hasL else np.zeros((1, n))
        Rb = bits[:nR] if hasR else np.zeros((1, n))
        # unary + L-R couplings
        base = np.zeros((nL, nR))
        if hasR:
            hR = H[self.hedge[:, j]]
            base += (Rb @ hR)[None, :]
            base += J * (Lb @ Rb.T)
        # vertical chain V_0..V_{n-2}; V_i field: H + J(L_i+L_{i+1}+R_i+R_{i+1})
        hV = H[self.vedge[:, j]]
        S = (Lb[:, None, :] + Rb[None, :, :])          # nL x nR x n
        F = hV[None, None, :] + J * (S[:, :, :-1] + S[:, :, 1:])   # nL x nR x (n-1)
        # forward chain: m0 (V=0), m1 (V=1) log-messages
        a0 = np.zeros((nL, nR))
        a1 = F[:, :, 0].copy()
        msgs = [(a0, a1)]
        for i in range(1, n - 1):
            n0 = _lse2(a0, a1)
            n1 = F[:, :, i] + _lse2(a0, a1 + J)
            a0, a1 = n0, n1
            msgs.append((a0, a1))
        w = base + _lse2(a0, a1)
        return w, F, msgs

    def run(self, H, J, nsamples=1, rng=None, want_marg=False):
        n = self.n
        ws, Fs, Ms = [], [], []
        for j in range(n):
            w, F, m = self._w(H, J, j)
            ws.append(w); Fs.append(F); Ms.append(m)
        # forward over cuts
        la = [ws[0][0]]                       # logalpha for C_0 (shape B)
        for j in range(1, n - 1):
            M = la[-1][:, None] + ws[j]
            mx = M.max(0)
            la.append(mx + np.log(np.exp(M - mx).sum(0)))
        last = la[-1] + ws[n - 1][:, 0]
        mx = last.max()
        logZ = mx + np.log(np.exp(last - mx).sum())
        samples = []
        rng = rng if rng is not None else np.random
        for _ in range(nsamples):
            x = np.zeros(self.g['E'], dtype=np.int8)
            p = np.exp(last - logZ)
            C = [None] * (n - 1)
            C[n - 2] = rng.choice(self.B, p=p / p.sum())
            for j in range(n - 2, 0, -1):
                lp = la[j - 1] + ws[j][:, C[j]]
                lp = np.exp(lp - lp.max())
                C[j - 1] = rng.choice(self.B, p=lp / lp.sum())
            for j in range(n - 1):
                x[self.hedge[:, j]] = self.bits[C[j]].astype(np.int8)
            for j in range(n):
                Li = C[j - 1] if j > 0 else 0
                Ri = C[j] if j < n - 1 else 0
                F = Fs[j][Li, Ri]
                msgs = Ms[j]
                # backward sample chain V_{n-2}..V_0
                a0, a1 = msgs[-1][0][Li, Ri], msgs[-1][1][Li, Ri]
                pv1 = 1.0 / (1.0 + np.exp(a0 - a1))
                v = 1 if rng.random() < pv1 else 0
                x[self.vedge[n - 2, j]] = v
                for i in range(n - 3, -1, -1):
                    b0, b1 = msgs[i][0][Li, Ri], msgs[i][1][Li, Ri]
                    # P(V_i | V_{i+1}=v) ~ exp(msg_i(V_i) + J V_i v)
                    pv1 = 1.0 / (1.0 + np.exp(b0 - (b1 + J * v)))
                    v = 1 if rng.random() < pv1 else 0
                    x[self.vedge[i, j]] = v
            samples.append(x)
        # analytic op count: per column B*B pairs x (n-1) chain steps x ~6 ops, plus forward B*B
        B = self.B
        self.ops_per_round = n * B * B * (n - 1) * 6 + (n - 1) * B * B * 2
        return logZ, samples
