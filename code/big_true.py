# 上限：本物の表で同じ部屋・同じ問題を解く（計画の側の限界を見る）
import sys, os, json, numpy as np
from e22_core import NA
from big import BigRoom, run_wet
seed, n, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng(seed); BigRoom(8, rng)
big = BigRoom(n, np.random.default_rng(seed * 7919 + n)); Tt = big.true_table()
SS = np.repeat(np.arange(big.NS), NA); AA = np.tile(np.arange(NA), big.NS); Ya = big.y(SS, Tt[SS, AA])
idx, pr = big.sparse_table(Ya + 1e-9)
pairs = big.pairs(Tt, np.random.default_rng(seed * 1000 + n), 100 if n <= 16 else 50)
rows = [run_wet(big, Tt, idx, pr, s0, gp, np.random.default_rng(seed * 100000 + s0 * 7 + gp), 32, 3 * n + 1, 4 * n, False) for s0, gp, L in pairs]
fails = [(L, st) for (ok, st), (_, _, L) in zip(rows, pairs) if not ok]
os.makedirs(OUT, exist_ok=True); json.dump(dict(seed=seed, n=n, ok=sum(r[0] for r in rows), N=len(rows), fails=fails, Ls=[p[2] for p in pairs]), open(f'{OUT}/seed{seed}_n{n}.json', 'w'))
print(seed, n, sum(r[0] for r in rows), len(rows), 'fails(L,steps)', fails, 'maxL', max(p[2] for p in pairs), flush=True)
