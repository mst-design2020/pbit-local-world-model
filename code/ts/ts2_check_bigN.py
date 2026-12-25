"""Diagnostic for the one 8x8 posterior where |z|>3 exceeded 1% (J=1.2, day 0 = prior): repeat with 5x more samples
and fresh seeds, to see whether the discrepancy persists (bias) or shrinks (chance under strong edge-edge correlation)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ts1core import make_grid, ColumnJT
from ts1run import prior_h
from ts2core import cftp2, nb_seed
g = make_grid(8); J = 1.2; Hp = np.full(g['E'], prior_h(8, J)); jt = ColumnJT(g)
out = {}
for rnd, seed in enumerate((101, 202)):
    nb_seed(seed); np.random.seed(seed + 1)
    N = 20000; o = np.zeros(5, np.int64)
    C = np.array([cftp2(Hp, J, g['ptr'], g['idx'], g['order'], o)[0] for _ in range(N)], float)
    S = np.array(jt.run(Hp, J, N, rng=np.random)[1], float)
    m1, m2 = C.mean(0), S.mean(0)
    z = (m1 - m2) / np.sqrt(m1 * (1 - m1) / N + m2 * (1 - m2) / N)
    f1, f2 = C.mean(1), S.mean(1)
    zf = (f1.mean() - f2.mean()) / np.sqrt(f1.var() / N + f2.var() / N)
    out['round%d' % rnd] = dict(N=N, frac_z_gt3=float((np.abs(z) > 3).mean()), max_abs_marg=float(np.abs(m1 - m2).max()),
                               frac_mean_cftp=float(f1.mean()), frac_mean_jt=float(f2.mean()), z_fraction=float(zf),
                               frac_sd=float(f1.std()))
    print(out['round%d' % rnd], flush=True)
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'ts', 'checks_ts2.json')
d = json.load(open(p)); d['8x8_J1.2_day0_bigN'] = out; json.dump(d, open(p, 'w'), indent=1)
