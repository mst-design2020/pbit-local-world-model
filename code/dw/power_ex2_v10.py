"""EX2 plan v10: N for the evaluation from the power seeds 2049-2096 (frozen D_A and b* actually run at the 8 rho).
New primary H1: G = geometric mean over the 8 rho of (seed-mean D_A / seed-mean b*); supported if the 97.5th
percentile of its paired seed bootstrap is below 1. For N = 96, 104, ..., 192: 2000 simulated experiments, each
drawing N seeds with replacement (jointly across rho) and applying that rule with a 2000-resample bootstrap.
N = ceil8(1.25 * smallest N with power >= 0.8), capped at 192; if none reaches 0.8, the evaluation is not run.
Also (descriptive): power at the chosen N when D_A's effect is shrunk to the upper 95% bound of G on the power seeds
(D_A multiplied by G_upper/G_hat, which moves G to G_upper and keeps the spread between seeds). Seed 20261230.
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
    pw[N] = power(N, DA, BS); print(N, pw[N], flush=True)
    if pw[N] >= 0.8:
        break
reach = [N for N in pw if pw[N] >= 0.8]
N80 = min(reach) if reach else None
Nfin = min(192, 8 * math.ceil(1.25 * N80 / 8)) if reach else None
hi_pow = None
if Nfin and g_hi < 1:
    DAs = DA * (g_hi / g_hat)                                   # multiplicative shift: G becomes G_upper, spread kept
    hi_pow = power(Nfin, DAs, BS)
out = dict(G_hat=g_hat, G_ci95=[g_lo, g_hi], power={str(k): v for k, v in pw.items()}, N80=N80, N=Nfin,
           run_eval=bool(reach), power_at_N_with_G_upper=hi_pow)
json.dump(out, open(R + '/power_summary_v10.json', 'w'), indent=1); print(json.dumps(out))
