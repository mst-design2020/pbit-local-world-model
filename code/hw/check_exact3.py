"""Distribution check on 3x3 (12 variables, 4096 states): Rao-Blackwell marginals and sampled
neighbour-pair probabilities from the bit-accurate circuit model vs exact enumeration, for
random field settings and F = 4, 6, 8, against a float Gibbs sampler with the same colour
order and the same run lengths. R independent runs give the Monte Carlo standard error.
usage: python check_exact3.py [R] [K] [F,LS,S ...]"""
import sys, itertools, numpy as np
from numba import njit
sys.path.insert(0, '.')
from pgmodel import Circuit
from gen_pgibbs import neighbours, colours
n, J = 3, 1.2
R = int(sys.argv[1]) if len(sys.argv) > 1 else 20
K = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
nb = neighbours(n); E = len(nb); col = np.array(colours(n))
ptr = np.zeros(E + 1, np.int64); idx = np.array([f for s in nb for f in s], np.int64)
for e, s in enumerate(nb): ptr[e + 1] = ptr[e] + len(s)
pairs = np.array([(e, f) for e in range(E) for f in nb[e] if e < f])
X = np.array(list(itertools.product([0, 1], repeat=E)))
def exact(H):
    lw = X @ H + J * (X[:, pairs[:, 0]] * X[:, pairs[:, 1]]).sum(1)
    w = np.exp(lw - lw.max()); w /= w.sum()
    return w @ X, w @ (X[:, pairs[:, 0]] * X[:, pairs[:, 1]])
@njit(cache=True)
def fgibbs(H, J, ptr, idx, col, x, K, seed, pairs):
    np.random.seed(seed)
    E = H.shape[0]; rb = np.zeros(E); pp = np.zeros(pairs.shape[0])
    for _ in range(K):
        for c in range(4):
            for e in range(E):
                if col[e] != c: continue
                f = H[e]
                for j in range(ptr[e], ptr[e + 1]): f += J * x[idx[j]]
                p = 1.0 / (1.0 + np.exp(-f)); rb[e] += p
                x[e] = 1 if np.random.random() < p else 0
        for i in range(pairs.shape[0]): pp[i] += x[pairs[i, 0]] * x[pairs[i, 1]]
    return rb / K, pp / K
rs = np.random.RandomState(0)
CONFIGS = ['float'] + [tuple(map(int, a.split(','))) for a in sys.argv[3:]] if len(sys.argv) > 3 else ['float', (4, 4, 1), (6, 4, 1), (8, 4, 1)]
print('R=%d runs of %d sweeps after 200 burn-in; mean error over edges (max), SE of the mean' % (R, K))
print('setting method   marg bias mean(max)   pair bias mean(max)   MC SE marg')
for trial in range(4):
    H = rs.normal(-3.4, 1.5, E)
    m0, p0 = exact(H)
    res = {}
    for F in CONFIGS:
        M = []; P = []
        for r in range(R):
            if F == 'float':
                x = np.zeros(E, np.int64); fgibbs(H, J, ptr, idx, col, x, 200, 1000 * trial + r, pairs)
                m, pp = fgibbs(H, J, ptr, idx, col, x, K, 10 ** 6 + 1000 * trial + r, pairs)
            else:
                c = Circuit(n, *F); c.set_J(J); c.set_h(H)
                c.set_seeds(rs.randint(1, 2 ** 32 - 1, E, dtype=np.int64)); c.set_state(np.zeros(E)); c.run(200)
                c.clear_acc(); pp = np.zeros(len(pairs))
                for b in range(K):
                    c.run(1); pp += c.s[pairs[:, 0]] * c.s[pairs[:, 1]]
                m, pp = c.marginals(K), pp / K
            M.append(m); P.append(pp)
        M, P = np.array(M), np.array(P)
        bm = np.abs(M.mean(0) - m0); bp = np.abs(P.mean(0) - p0); se = M.std(0, ddof=1).max() / np.sqrt(R)
        print('%d       %-10s   %.4f (%.4f)        %.4f (%.4f)        %.4f' % (trial, str(F).replace(' ', ''), bm.mean(), bm.max(), bp.mean(), bp.max(), se))
