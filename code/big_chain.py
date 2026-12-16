# 大きな部屋の本番を「順番に答えるネットワークのつながり」で。部屋・問題は big_run.py と同じ（普通のAIの結果はそちらを使う）。
import sys, os, json, time, numpy as np
from e22_core import NA
from big import BigRoom, run_wet
from chain import Chain
seed, n, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
CFG = dict(n_data=20000, H=64, epochs=20, lr=0.003, tavg=20, val_frac=0.2, table_sweeps=200, table_burn=20,
           wet_K=32, n_iter=3 * n + 1, max_steps=4 * n, n_pairs=100 if n <= 16 else 50)
rng = np.random.default_rng(seed)
small = BigRoom(8, rng); S, A, S2 = small.random_data(rng, CFG['n_data']); C = small.cond(S, A); Y = small.y(S, S2)
t0 = time.time(); ch = Chain(C.shape[1], CFG['H'], rng, CFG['epochs'], CFG['lr'], CFG['tavg'], CFG['val_frac'], log=lambda *a: None).fit(C, Y); sec = time.time() - t0
big = BigRoom(n, np.random.default_rng(seed * 7919 + n)); Tt = big.true_table()
SS = np.repeat(np.arange(big.NS), NA); AA = np.tile(np.arange(NA), big.NS); Ca = big.cond(SS, AA); Ya = big.y(SS, Tt[SS, AA])
live = np.array([big.sdec(s)[0] in big.free for s in SS])
J = ch.predict_joint(Ca, CFG['table_sweeps'], CFG['table_burn'])
truth = Ya[:, 0:3].argmax(1) * 27 + Ya[:, 3:6].argmax(1) * 9 + Ya[:, 6:9].argmax(1) * 3 + Ya[:, 9:12].argmax(1)
idx, pr = big.sparse_table_joint(J)
res = dict(seed=seed, n=n, cfg=CFG, order=[int(o) for o in ch.order], train_sec=sec, all_acc=float((J.argmax(1) == truth)[live].mean()), methods={})
pairs = big.pairs(Tt, np.random.default_rng(seed * 1000 + n), CFG['n_pairs'])
for name, check in [('wet_chain', False), ('check_chain', True)]:
    rows = []
    for s0, gp, L in pairs:
        ok, st = run_wet(big, Tt, idx, pr, s0, gp, np.random.default_rng(seed * 100000 + s0 * 7 + gp), CFG['wet_K'], CFG['n_iter'], CFG['max_steps'], check)
        rows.append(dict(ok=bool(ok), steps=int(st), L=int(L)))
    res['methods'][name] = rows
os.makedirs(OUT, exist_ok=True); json.dump(res, open(f'{OUT}/seed{seed}_n{n}.json', 'w'), ensure_ascii=False)
print(seed, n, res['order'], round(res['all_acc'], 3), {k: f"{sum(r['ok'] for r in v)}/{len(v)}" for k, v in res['methods'].items()}, f'{sec:.0f}s', flush=True)
