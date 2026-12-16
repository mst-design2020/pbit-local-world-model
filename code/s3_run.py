# 新系列3（仮）本番：周りで覚えるp-bitのネットワーク（共有＋場所、Adam、揺らした側は有限回の時間平均で数える）
# 部屋1〜5 × 普通／滑らない床15% × 100問。設定は開発用の部屋0で決めたもの、変えない。
import sys, os, json, time, numpy as np
from e22_core import *; from local_rbm import *; from nure_plan import make_wet_planner; import nure_run as R
seed, sticky = int(sys.argv[1]), float(sys.argv[2]); OUT = sys.argv[3]
CFG = dict(n_data=20000, H=128, epochs=20, lr=0.003, tavg=20, view_r=R_VIEW, use_pos=True,
           table_sweeps=200, table_burn=20, wet_K=32, wet_iter=25, max_steps=30, n_pairs=100, mlp_hidden=128, mlp_epochs=30)
rng = np.random.default_rng(seed); room = SlipRoom(rng, 0.15, sticky); Tt = true_table(room)
S, A, S2 = random_data(room, rng, CFG['n_data']); C = cond_vec(room, S, A, True); Y = y_vec(S, S2)
SS = np.repeat(np.arange(NS), NA); AA = np.tile(np.arange(NA), NS); Ca = cond_vec(room, SS, AA, True); Ya = y_vec(SS, Tt[SS, AA])
live = np.array([sdec(s)[0] in room.free for s in SS])

def adam_loop(params, grad_fn, X, Yd, epochs, lr):
    M = {k: 0 * v for k, v in params.items()}; V = {k: 0 * v for k, v in params.items()}; t = 0
    for e in range(epochs):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), 100):
            g = grad_fn(X[perm[i:i+100]], Yd[perm[i:i+100]]); t += 1
            for k in params:
                M[k] = .9 * M[k] + .1 * g[k]; V[k] = .999 * V[k] + .001 * g[k] ** 2
                params[k] += lr * (M[k] / (1 - .9 ** t)) / (np.sqrt(V[k] / (1 - .999 ** t)) + 1e-8)

# p-bitのネットワーク：押さえた時（データ）−揺らした時（K回の時間平均）の差で直す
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
_, P_rbm = m.gibbs(Ca, sample_groups(Ca @ m.B + m.by, YG, rng), CFG['table_sweeps'], acc_from=CFG['table_burn'])

# 比べ相手：同じ入力の普通のAI（MLP、逆伝播）
H = CFG['mlp_hidden']; Q = dict(W1=rng.normal(0, np.sqrt(2 / C.shape[1]), (C.shape[1], H)), b1=np.zeros(H),
                                W2=rng.normal(0, np.sqrt(1 / H), (H, NY)), b2=np.zeros(NY))
def g_mlp(x, y):
    h = np.maximum(x @ Q['W1'] + Q['b1'], 0); lg = h @ Q['W2'] + Q['b2']; d = np.zeros_like(lg)
    for a, b in YG: d[:, a:b] = y[:, a:b] - softmax(lg[:, a:b])
    d /= len(x); dh = (d @ Q['W2'].T) * (h > 0)
    return dict(W1=x.T @ dh, b1=dh.sum(0), W2=h.T @ d, b2=d.sum(0))
adam_loop(Q, g_mlp, C, Y, CFG['mlp_epochs'], 1e-3)
lg = np.maximum(Ca @ Q['W1'] + Q['b1'], 0) @ Q['W2'] + Q['b2']
P_mlp = np.concatenate([softmax(lg[:, a:b]) for a, b in YG], 1)

def to_table(P):
    T = np.zeros((NS * NA, NS))
    for i, s in enumerate(SS):
        p, _, _ = sdec(int(s)); x, y = divmod(p, N)
        for dx in range(3):
            for dy in range(3):
                x2, y2 = x + dx - 1, y + dy - 1
                if 0 <= x2 < N and 0 <= y2 < N:
                    T[i, [sid(x2 * N + y2, vx - 1, vy - 1) for vx in range(3) for vy in range(3)]] += P[i, dx] * P[i, 3 + dy] * np.outer(P[i, 6:9], P[i, 9:12]).ravel()
    return (T / T.sum(1, keepdims=True)).reshape(NS, NA, NS)
acc = lambda P: float(np.all([P[:, a:b].argmax(1) == Ya[:, a:b].argmax(1) for a, b in YG], 0)[live].mean())
tabs = {'rbm': to_table(P_rbm), 'mlp': to_table(P_mlp)}
res = dict(seed=seed, sticky=sticky, cfg=CFG, rbm_sec=rbm_sec, all_acc=dict(rbm=acc(P_rbm), mlp=acc(P_mlp)), methods={})
pairs = make_pairs(room, Tt, np.random.default_rng(seed * 1000 + 7), CFG['n_pairs'])
def episode(tab, s0, gp, r, check):
    t = tab.copy(); pl, _ = make_wet_planner(t, gp, r, CFG['wet_K'], CFG['wet_iter']); s = s0
    for k in range(CFG['max_steps']):
        if sdec(s)[0] == gp: return True, k
        a, _, _ = pl(s); s2 = Tt[s, a]
        if check and t[s, a].argmax() != s2:
            t[s, a] = 0; t[s, a, s2] = 1; pl, _ = make_wet_planner(t, gp, r, CFG['wet_K'], CFG['wet_iter'])
        s = s2
    return sdec(s)[0] == gp, CFG['max_steps']
for name, src, check in [('wet_rbm', 'rbm', False), ('check_rbm', 'rbm', True), ('wet_mlp', 'mlp', False), ('check_mlp', 'mlp', True)]:
    rows = []
    for s0, gp, L in pairs:
        ok, st = episode(tabs[src], s0, gp, np.random.default_rng(seed * 100000 + s0 * 100 + gp), check)
        rows.append(dict(ok=bool(ok), steps=st, L=int(L)))
    res['methods'][name] = rows
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(f'{OUT}/room{seed}_s{sticky}.json', 'w'), ensure_ascii=False)
print(seed, sticky, res['all_acc'], {k: sum(r['ok'] for r in v) for k, v in res['methods'].items()}, f'{rbm_sec:.0f}s', flush=True)
