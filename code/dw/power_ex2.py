"""EX2 (plan v9): N for stage 2 from the power seeds 2049-2096 (frozen D_A, b*, table actually run at the 8 rho).
For N = 96, 104, ..., 192: 2000 simulated experiments, each drawing N seeds with replacement (jointly across rho)
and applying the H1 decision with a 2000-resample bootstrap; 'supported' counts as success, everything else
(including 'undetermined') as failure. N = ceil8(1.25 * smallest N with power >= 0.8), capped at 192; if no N in
the range reaches 0.8, stage 2 is not run. Also: power at the chosen N when D_A's effect is shrunk to the lower 95%
bootstrap bound of r on the power seeds (descriptive). Seed 20261229. Writes results/dw/ex2/power_summary.json."""
import json, os, math
import numpy as np
from ex2stats import boot_delta, boot_idx, h1_decision
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/dw/ex2')
fz = json.load(open(R + '/frozen.json')); RH = [float(r) for r in fz['table']]
SEEDS = list(range(2049, 2097)); NSIM, NB, SEED = 2000, 2000, 20261229


def load(arm):
    return np.array([[list(json.load(open('%s/power/%s_r%g_i%d.json' % (R, arm, r, i)))['methods'].values())[0]['Rmean']
                      for r in RH] for i in SEEDS])


DA, BS, TB = load('D_A'), load('bstar'), load('table')
rng = np.random.RandomState(SEED)


def r_of(DA, BS, TB):
    a, b, t = DA.mean(0), BS.mean(0), TB.mean(0)
    return np.log(a / b).sum() / np.log(t / b).sum()


r_hat = float(r_of(DA, BS, TB))
rb = []
for idx in boot_idx(rng, len(SEEDS), NB):
    rb.append(r_of(DA[idx], BS[idx], TB[idx]))
r_lo, r_hi = [float(v) for v in np.quantile(rb, [0.025, 0.975])]


def power(N, DA, BS, TB):
    ok = 0
    for _ in range(NSIM):
        s = rng.randint(len(SEEDS), size=N)
        d, den = boot_delta(DA[s], BS[s], TB[s], boot_idx(rng, N, NB))
        lo, hi = np.quantile(d, [0.025, 0.975]); dl = np.quantile(den, 0.025)
        ok += h1_decision(lo, hi, dl) == 'supported'
    return ok / NSIM


pw = {}
for N in range(96, 193, 8):
    pw[N] = power(N, DA, BS, TB); print(N, pw[N], flush=True)
    if pw[N] >= 0.8:
        break
reach = [N for N in pw if pw[N] >= 0.8]
if reach:
    N80 = min(reach); Nfin = min(192, 8 * math.ceil(1.25 * N80 / 8)); run2 = True
else:
    N80 = None; Nfin = None; run2 = False
lo_pow = None
if run2 and r_hat > 0:
    DAs = BS * (DA / BS) ** (max(r_lo, 0.0) / r_hat)        # effect shrunk to the lower bound of r
    lo_pow = power(Nfin, DAs, BS, TB)
out = dict(r_hat=r_hat, r_ci95=[r_lo, r_hi], power={str(k): v for k, v in pw.items()}, N80=N80, N=Nfin,
           run_stage2=run2, power_at_N_with_r_lower=lo_pow, power_at_192=pw.get(192),
           seed_mean={a: {str(r): float(x) for r, x in zip(RH, M.mean(0))} for a, M in (('D_A', DA), ('bstar', BS), ('table', TB))})
json.dump(out, open(R + '/power_summary.json', 'w'), indent=1)
print(json.dumps({k: out[k] for k in ('r_hat', 'r_ci95', 'N80', 'N', 'run_stage2', 'power_at_N_with_r_lower')}))
