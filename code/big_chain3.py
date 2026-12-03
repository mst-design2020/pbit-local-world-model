# 本番2：つながり（揺らし続けた極限の平均で学ぶ）＋学ぶ部屋4つ×2万歩。普通のAIにも全く同じデータ。
# 試す部屋・問題は big_run.py と同じ（学び直さない、初めての部屋）。
import sys, os, json, time, numpy as np
from e22_core import NA, softmax
from local_rbm import YG, NY
from big import BigRoom, run_wet
from chain import Chain, Adam
import pickle
seed, n, OUT, KK = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])  # n=0 なら学ぶだけ（保存）
CFG = dict(n_rooms=4, steps_per_room=20000, H=64, epochs=20, lr=0.003, K=KK, val_frac=0.2, table_sweeps=200, table_burn=20,
           mlp_hidden=128, mlp_epochs=30, wet_K=32, n_iter=3 * n + 1, max_steps=4 * n, n_pairs=100 if n <= 16 else 50)
os.makedirs(OUT, exist_ok=True); MP = f'{OUT}/model_seed{seed}.pkl'
rng = np.random.default_rng(seed); Cs, Ys = [], []
for _ in range(CFG['n_rooms']):
    small = BigRoom(8, rng); S, A, S2 = small.random_data(rng, CFG['steps_per_room']); Cs.append(small.cond(S, A)); Ys.append(small.y(S, S2))
C = np.concatenate(Cs); Y = np.concatenate(Ys)
if os.path.exists(MP):
    ch, Q, sec = pickle.load(open(MP, 'rb'))
else:
  t0 = time.time(); ch = Chain(C.shape[1], CFG['H'], rng, CFG['epochs'], CFG['lr'], CFG['K'], CFG['val_frac'], log=lambda *a: None).fit(C, Y); sec = time.time() - t0
  H = CFG['mlp_hidden']; Q = dict(W1=rng.normal(0, np.sqrt(2 / C.shape[1]), (C.shape[1], H)), b1=np.zeros(H), W2=rng.normal(0, np.sqrt(1 / H), (H, NY)), b2=np.zeros(NY)); oq = Adam(Q)
  def g(x, y):
    h = np.maximum(x @ Q['W1'] + Q['b1'], 0); lg = h @ Q['W2'] + Q['b2']; d = np.zeros_like(lg)
    for a, b in YG: d[:, a:b] = y[:, a:b] - softmax(lg[:, a:b])
    d /= len(x); dh = (d @ Q['W2'].T) * (h > 0); return dict(W1=x.T @ dh, b1=dh.sum(0), W2=h.T @ d, b2=d.sum(0))
  for e in range(CFG['mlp_epochs']):
    perm = rng.permutation(len(C))
    for i in range(0, len(C), 100): oq.step(g(C[perm[i:i+100]], Y[perm[i:i+100]]), 1e-3)
  ch.rng = None; ch.log = None
  for net in ch.nets: net.rng = None
  pickle.dump((ch, Q, sec), open(MP, 'wb'))
ch.rng = rng
for net in ch.nets: net.rng = rng
if n == 0: print('学び終わり', seed, f'{sec:.0f}s', flush=True); sys.exit()
big = BigRoom(n, np.random.default_rng(seed * 7919 + n)); Tt = big.true_table()
SS = np.repeat(np.arange(big.NS), NA); AA = np.tile(np.arange(NA), big.NS); Ca = big.cond(SS, AA); Ya = big.y(SS, Tt[SS, AA])
live = np.array([big.sdec(s)[0] in big.free for s in SS])
truth = Ya[:, 0:3].argmax(1) * 27 + Ya[:, 3:6].argmax(1) * 9 + Ya[:, 6:9].argmax(1) * 3 + Ya[:, 9:12].argmax(1)
J = ch.predict_joint(Ca, CFG['table_sweeps'], CFG['table_burn'])
lg = np.maximum(Ca @ Q['W1'] + Q['b1'], 0) @ Q['W2'] + Q['b2']; P = np.concatenate([softmax(lg[:, a:b]) for a, b in YG], 1)
okm = np.all([P[:, a:b].argmax(1) == Ya[:, a:b].argmax(1) for a, b in YG], 0)
tabs = {'chain': big.sparse_table_joint(J), 'mlp': big.sparse_table(P + 1e-12)}
res = dict(seed=seed, n=n, cfg=CFG, order=[int(o) for o in ch.order], train_sec=sec,
           all_acc=dict(chain=float((J.argmax(1) == truth)[live].mean()), mlp=float(okm[live].mean())), methods={})
pairs = big.pairs(Tt, np.random.default_rng(seed * 1000 + n), CFG['n_pairs'])
for src in ['chain', 'mlp']:
    for check in [False, True]:
        rows = []
        for s0, gp, L in pairs:
            ok, st = run_wet(big, Tt, *tabs[src], s0, gp, np.random.default_rng(seed * 100000 + s0 * 7 + gp), CFG['wet_K'], CFG['n_iter'], CFG['max_steps'], check)
            rows.append(dict(ok=bool(ok), steps=int(st), L=int(L)))
        res['methods'][f"{'check' if check else 'wet'}_{src}"] = rows
os.makedirs(OUT, exist_ok=True); json.dump(res, open(f'{OUT}/seed{seed}_n{n}.json', 'w'), ensure_ascii=False)
print(seed, n, res['order'], {k: round(v, 4) for k, v in res['all_acc'].items()}, {k: f"{sum(r['ok'] for r in v)}/{len(v)}" for k, v in res['methods'].items()}, flush=True)
