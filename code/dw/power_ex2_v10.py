"""EX2 plan v10: N for the evaluation from the power seeds 2049-2096 (frozen D_A and b* actually run at the 8 rho).
New primary H1: G = geometric mean over the 8 rho of (seed-mean D_A / seed-mean b*); supported if the 97.5th
percentile of its paired seed bootstrap is below 1. For N = 96, 104, ..., 192: 2000 simulated experiments, each
drawing N seeds with replacement (jointly across rho) and applying that rule with a 2000-resample bootstrap.
Rule (v10): if no N in the grid reaches power 0.8 at the point estimate, the evaluation is not run. Otherwise the
effect is shrunk to the upper end of the 95% interval of G on the power seeds (D_A multiplied by G_upper/G_hat, which
moves G to G_upper and keeps the spread between seeds), and N = smallest grid N with power >= 0.8 under that shrunk
effect, or 192 (the cap of plan v9) if none reaches it. Power at the point estimate is also reported. Seed 20261230.
Writes results/dw/ex2/power_summary_v10.json."""
import json, os, math
import numpy as np
from ex2stats import boot_idx
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/dw/ex2')
fz = json.load(open(R + '/frozen.json')); RH = [float(r) for r in fz['table']]
SEEDS = list(range(2049, 2097)); NSIM, NB, SEED = 2000, 2000, 20261230


def load(arm):
    return np.array([[list(json.load(open('%s/power/%s_r%g_i%d.json' % (R, arm, r, i)))['methods'].values())[0]['Rmean']
                      for r in RH] for i in SEEDS])


DA, BS = load('D_A'), load('bstar')
rng = np.random.RandomState(SEED)


def G(a, b):
    return np.exp(np.log(a.mean(-2) / b.mean(-2)).mean(-1))


g_hat = float(G(DA, BS)); idx = boot_idx(rng, len(SEEDS), NB)
gb = G(DA[idx], BS[idx]); g_lo, g_hi = [float(v) for v in np.quantile(gb, [0.025, 0.975])]


def power(N, DA, BS):
    ok = 0
    for _ in range(NSIM):
        s = rng.randint(len(SEEDS), size=N); bi = boot_idx(rng, N, NB)
        ok += np.quantile(G(DA[s][bi], BS[s][bi]), 0.975) < 1
    return ok / NSIM


pw = {}
for N in range(96, 193, 8):
    pw[N] = power(N, DA, BS); print('point', N, pw[N], flush=True)
    if pw[N] >= 0.8:
        break
run = any(v >= 0.8 for v in pw.values())
DAs = DA * (g_hi / g_hat)
pws = {}
if run:
    for N in range(96, 193, 8):
        pws[N] = power(N, DAs, BS); print('shrunk', N, pws[N], flush=True)
        if pws[N] >= 0.8:
            break
reach = [N for N in pws if pws[N] >= 0.8]
Nfin = (min(reach) if reach else 192) if run else None
out = dict(G_hat=g_hat, G_ci95=[g_lo, g_hi], power_point={str(k): v for k, v in pw.items()},
           power_shrunk_to_G_upper={str(k): v for k, v in pws.items()}, N=Nfin, run_eval=run)
json.dump(out, open(R + '/power_summary_v10.json', 'w'), indent=1); print(json.dumps(out))
