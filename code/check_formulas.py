# Checks the code against the formulas in the README ("How the computation works").
# 1. K=0 free phase: chain.SmallRBM.grad with K=0 equals the exact gradient of log p(y|c),
#    where p(y|c) is computed by listing every hidden state h (brute force).
# 2. K=100 free phase: averaged over many runs, the sampled gradient approaches the K=0 one.
# 3. Prediction: SmallRBM.predict (Gibbs time average) approaches the exact p(y|c).
# 4. Chain.joint: the 81 values sum to 1 and equal the product of the conditionals.
# 5. Wet planner: with a deterministic table, the first-wet time equals the exact
#    backward shortest distance (BFS) to the goal.
# Usage: cd code; python check_formulas.py   (about a minute on one CPU core)
import itertools, numpy as np
from collections import deque
from chain import SmallRBM, Chain
from e22_core import softmax, NA
from big import BigRoom, wet_map

rng = np.random.default_rng(0)
ok_all = True
def report(name, err, tol):
    global ok_all
    ok = err < tol; ok_all &= ok
    print(f'{"OK  " if ok else "FAIL"} {name}: max difference {err:.2e} (tolerance {tol:.0e})')

def exact_p(net, c):
    """p(y|c) by listing all 2^H hidden states."""
    Hs = np.array(list(itertools.product([0, 1], repeat=net.H)), float)
    out = []
    for ci in c:
        lg = []
        for y in range(3):
            e = np.zeros(3); e[y] = 1
            negE = ci @ net.Wc @ Hs.T + e @ net.Wy @ Hs.T + net.bh @ Hs.T + ci @ net.B @ e + net.by @ e
            lg.append(np.logaddexp.reduce(negE))
        out.append(softmax(np.array(lg)))
    return np.array(out)

def loglik(net, c, y0):
    return float(np.mean(np.log((exact_p(net, c) * y0).sum(1))))

def random_net(nc, H, K):
    net = SmallRBM(nc, H, np.random.default_rng(1), K)
    for k in ['Wc', 'Wy', 'B', 'by', 'bh']:
        getattr(net, k)[...] = rng.normal(0, 0.7, getattr(net, k).shape)
    return net

nc, H, m = 6, 8, 5
c = (rng.random((m, nc)) < 0.5) * 1.
y0 = np.eye(3)[rng.integers(0, 3, m)]

# 1. K=0 gradient = exact gradient of the mean log-likelihood (finite differences)
net = random_net(nc, H, 0); g = net.grad(c, y0); err = 0
for k in ['Wc', 'Wy', 'B', 'by', 'bh']:
    P = getattr(net, k)
    for i in np.ndindex(P.shape):
        old = P[i]; P[i] = old + 1e-5; lp = loglik(net, c, y0); P[i] = old - 1e-5; lm = loglik(net, c, y0); P[i] = old
        err = max(err, abs((lp - lm) / 2e-5 - g[k][i]))
report('1. K=0 gradient vs exact d log p(y|c)', err, 1e-6)

# 2. K=100 gradient, averaged over runs, vs K=0 gradient
net100 = random_net(nc, H, 100)
for k in ['Wc', 'Wy', 'B', 'by', 'bh']: getattr(net100, k)[...] = getattr(net, k)
acc = None; R = 300
for r in range(R):
    gr = net100.grad(c, y0); acc = gr if acc is None else {k: acc[k] + gr[k] for k in acc}
err = max(np.abs(acc[k] / R - g[k]).max() for k in g)
report('2. K=100 gradient (mean of 300 runs) vs K=0 gradient', err, 0.03)

# 3. Gibbs time average vs exact p(y|c)
pe = exact_p(net, c); pg = net.predict(c, sweeps=20000, burn=200)
report('3. predict (20,000 sweeps) vs exact p(y|c)', np.abs(pg - pe).max(), 0.02)

# 4. Chain.joint = product of conditionals, sums to 1
ch = Chain(nc, H, np.random.default_rng(2)); ch.order = [2, 0, 3, 1]
ch.nets = [random_net(nc + 3 * k, H, 0) for k in range(4)]
J = ch.predict_joint(c, sweeps=20000, burn=200)
err_sum = np.abs(J.sum(1) - 1).max()
Je = np.zeros((m, 3, 3, 3, 3))
for vals in itertools.product(range(3), repeat=4):
    p = np.ones(m)
    for k in range(4):
        Xc = np.concatenate([c] + [np.eye(3)[[vals[j]] * m] for j in range(k)], 1)
        p = p * exact_p(ch.nets[k], Xc)[:, vals[k]]
    idx = [0] * 4
    for k, gi in enumerate(ch.order): idx[gi] = vals[k]
    Je[(slice(None),) + tuple(idx)] = p
report('4a. Chain.joint sums to 1', err_sum, 1e-9)
report('4b. Chain.joint vs exact product of conditionals', np.abs(J - Je.reshape(m, 81)).max(), 0.02)

# 5. Wet planner on a deterministic table = backward BFS distance
room = BigRoom(16, np.random.default_rng(3)); T = room.true_table()
idx = np.zeros((room.NS, NA, 81), int); pr = np.zeros((room.NS, NA, 81)); idx[..., 0] = T; pr[..., 0] = 1
gp = room.free[0]; n_iter = 3 * room.n + 1
D = wet_map(room, idx, pr, gp, np.random.default_rng(4), 4, n_iter)
rev = [[] for _ in range(room.NS)]
for s in range(room.NS):
    for a in range(NA): rev[T[s, a]].append(s)
dist = np.full(room.NS, n_iter + 1.); q = deque()
for s in range(room.NS):
    if room.sdec(s)[0] == gp: dist[s] = 0; q.append(s)
while q:
    u = q.popleft()
    for v in rev[u]:
        if dist[v] > dist[u] + 1 and dist[u] + 1 <= n_iter: dist[v] = dist[u] + 1; q.append(v)
report('5. wet first time (deterministic table) vs backward BFS distance', np.abs(D - dist).max(), 1e-9)

print('\nall checks passed' if ok_all else '\nSOME CHECKS FAILED')
