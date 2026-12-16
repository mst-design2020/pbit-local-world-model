# 大きくしても使えるか：8×8で学んだネットワーク（共有の部分だけ）を、学び直さずに n×n の部屋で使う。
import sys, os, json, time, numpy as np
from e22_core import sample_groups, softmax, sig, NA
from local_rbm import LocRBM, YG, NY
from big import BigRoom, run_wet
seed, n, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
CFG = dict(n_data=20000, H=128, epochs=20, lr=0.003, tavg=20, table_sweeps=200, table_burn=20,
           wet_K=32, n_iter=3 * n + 1, max_steps=4 * n, n_pairs=100 if n <= 16 else 50, mlp_hidden=128, mlp_epochs=30)
rng = np.random.default_rng(seed)
small = BigRoom(8, rng); S, A, S2 = small.random_data(rng, CFG['n_data']); C = small.cond(S, A); Y = small.y(S, S2)

def adam_loop(params, grad_fn, X, Yd, epochs, lr):
    M = {k: 0 * v for k, v in params.items()}; V = {k: 0 * v for k, v in params.items()}; t = 0
    for e in range(epochs):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), 100):
            g = grad_fn(X[perm[i:i+100]], Yd[perm[i:i+100]]); t += 1
            for k in params:
                M[k] = .9 * M[k] + .1 * g[k]; V[k] = .999 * V[k] + .001 * g[k] ** 2
                params[k] += lr * (M[k] / (1 - .9 ** t)) / (np.sqrt(V[k] / (1 - .999 ** t)) + 1e-8)

m = LocRBM(C.shape[1], CFG['H'], rng); P_ = dict(Wc=m.Wc, Wy=m.Wy, B=m.B, by=m.by, bh=m.bh)
def g_rbm(c, y0):
    mm = len(c); K = CFG['tavg']; hc = c @ m.Wc + m.bh; yb = c @ m.B + m.by; ph0 = sig(hc + y0 @ m.Wy); y = y0.copy()
    Ey = 0; Eh = 0; Eyh = 0
    for _ in range(K):
        h = (rng.random((mm, m.H)) < sig(hc + y @ m.Wy)) * 1.
        y = sample_groups(h @ m.Wy.T + yb, YG, rng); ph = sig(hc + y @ m.Wy)
        Ey = Ey + y / K; Eh = Eh + ph / K; Eyh = Eyh + y.T @ ph / (K * mm)
    return dict(Wc=(c.T @ ph0 - c.T @ Eh) / mm, Wy=y0.T @ ph0 / mm - Eyh, B=(c.T @ y0 - c.T @ Ey) / mm,
                by=y0.mean(0) - Ey.mean(0), bh=ph0.mean(0) - Eh.mean(0))
t0 = time.time(); adam_loop(P_, g_rbm, C, Y, CFG['epochs'], CFG['lr']); rbm_sec = time.time() - t0
H = CFG['mlp_hidden']; Q = dict(W1=rng.normal(0, np.sqrt(2 / C.shape[1]), (C.shape[1], H)), b1=np.zeros(H),
                                W2=rng.normal(0, np.sqrt(1 / H), (H, NY)), b2=np.zeros(NY))
def g_mlp(x, y):
    h = np.maximum(x @ Q['W1'] + Q['b1'], 0); lg = h @ Q['W2'] + Q['b2']; d = np.zeros_like(lg)
    for a, b in YG: d[:, a:b] = y[:, a:b] - softmax(lg[:, a:b])
    d /= len(x); dh = (d @ Q['W2'].T) * (h > 0)
    return dict(W1=x.T @ dh, b1=dh.sum(0), W2=h.T @ d, b2=d.sum(0))
adam_loop(Q, g_mlp, C, Y, CFG['mlp_epochs'], 1e-3)

# 大きな部屋（学び直さない）
big = BigRoom(n, np.random.default_rng(seed * 7919 + n)); Tt = big.true_table()
SS = np.repeat(np.arange(big.NS), NA); AA = np.tile(np.arange(NA), big.NS); Ca = big.cond(SS, AA); Ya = big.y(SS, Tt[SS, AA])
live = np.array([big.sdec(s)[0] in big.free for s in SS])
_, P_rbm = m.gibbs(Ca, sample_groups(Ca @ m.B + m.by, YG, rng), CFG['table_sweeps'], acc_from=CFG['table_burn'])
lg = np.maximum(Ca @ Q['W1'] + Q['b1'], 0) @ Q['W2'] + Q['b2']; P_mlp = np.concatenate([softmax(lg[:, a:b]) for a, b in YG], 1)
acc = lambda P: float(np.all([P[:, a:b].argmax(1) == Ya[:, a:b].argmax(1) for a, b in YG], 0)[live].mean())
tabs = {'rbm': big.sparse_table(P_rbm + 1e-12), 'mlp': big.sparse_table(P_mlp + 1e-12)}
res = dict(seed=seed, n=n, cfg=CFG, rbm_sec=rbm_sec, all_acc=dict(rbm=acc(P_rbm), mlp=acc(P_mlp)), methods={})
pairs = big.pairs(Tt, np.random.default_rng(seed * 1000 + n), CFG['n_pairs'])
for name, src, check in [('wet_rbm', 'rbm', False), ('check_rbm', 'rbm', True), ('wet_mlp', 'mlp', False), ('check_mlp', 'mlp', True)]:
    rows = []
    for s0, gp, L in pairs:
        ok, st = run_wet(big, Tt, *tabs[src], s0, gp, np.random.default_rng(seed * 100000 + s0 * 7 + gp), CFG['wet_K'], CFG['n_iter'], CFG['max_steps'], check)
        rows.append(dict(ok=bool(ok), steps=int(st), L=int(L)))
    res['methods'][name] = rows
os.makedirs(OUT, exist_ok=True); json.dump(res, open(f'{OUT}/seed{seed}_n{n}.json', 'w'), ensure_ascii=False)
print(seed, n, {k: round(v, 3) for k, v in res['all_acc'].items()}, {k: f"{sum(r['ok'] for r in v)}/{len(v)}" for k, v in res['methods'].items()}, flush=True)
