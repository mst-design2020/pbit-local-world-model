"""EX2 (plan v9) confirmatory analysis, run once after all evaluation files exist.
Seeds 2101 .. 2100+N (N from results/dw/ex2/power_summary.json), 8 rho, arms from frozen.json.
H1: Delta = sum_rho log(mean D_A / mean b*) - 0.5 sum_rho log(mean table / mean b*); paired seed bootstrap
(seeds resampled jointly across rho and arms), 20000 resamples, seed 20261231; supported if the 97.5th percentile of
Delta < 0, not supported if the 2.5th percentile > 0, otherwise inconclusive; undetermined if the 2.5th percentile
of sum_rho log(mean b* / mean table) <= 0. Secondary H2-H5: one-sided bootstrap p (fraction of resamples on the
wrong side of the line), Holm over the four at 0.05, one-sided upper bounds at the Holm-adjusted level.
Stops on any mismatch of files, seeds, rho, T or recorded settings. Writes results/dw/ex2/eval_summary.json."""
import json, os, sys
import numpy as np
from ex2stats import boot_idx, h1_decision
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/dw/ex2')
fz = json.load(open(R + '/frozen.json')); pw = json.load(open(R + '/power_summary.json'))
if not pw['run_stage2']:
    sys.exit('stage 2 was not to be run')
N = int(pw['N']); SEEDS = list(range(2101, 2101 + N)); RH = [float(r) for r in fz['table']]
ARMS = ['D_A', 'D_B', 'D_C', 'D_D', 'table', 'bstar', 'G1024', 'Gw', 'BoB']
NB, SEED = 20000, 20261231
Rm = {a: np.zeros((N, len(RH))) for a in ARMS}; bdist = {a: {} for a in ARMS if a.startswith('D_')}
for a in ARMS:
    for j, r in enumerate(RH):
        bs = []
        for n, i in enumerate(SEEDS):
            f = '%s/eval/%s_r%g_i%d.json' % (R, a, r, i)
            if not os.path.exists(f):
                sys.exit('missing ' + f)
            d = json.load(open(f))
            if d['inst'] != i or abs(d['rho'] - r) > 1e-12 or d['T'] != 1000:
                sys.exit('mismatch ' + f)
            m = list(d['methods'].values())[0]
            if a.startswith('D_'):
                env = m['ex2']['env']
                for k, v in fz['rules'][a].items():
                    if k.startswith('DW_') and abs(float(env[k]) - float(v)) > 1e-9 * max(1, abs(float(v))):
                        sys.exit('setting mismatch %s %s' % (f, k))
                bs.extend(m['ex2']['b'])
            Rm[a][n, j] = m['Rmean']
        if a in bdist:
            v, c = np.unique(bs, return_counts=True); bdist[a][str(r)] = {str(int(x)): int(y) for x, y in zip(v, c)}
rng = np.random.RandomState(SEED); idx = boot_idx(rng, N, NB)
M = {a: Rm[a][idx].mean(1) for a in ARMS}                     # (B, rho) bootstrap seed means
P = {a: Rm[a].mean(0) for a in ARMS}                          # point seed means


def gm(num, den, cols):
    cols = [RH.index(c) for c in cols]
    return np.exp(np.log(num[..., cols] / den[..., cols]).mean(-1))


d_pt = float(np.log(P['D_A'] / P['bstar']).sum() - 0.5 * np.log(P['table'] / P['bstar']).sum())
d_b = np.log(M['D_A'] / M['bstar']).sum(1) - 0.5 * np.log(M['table'] / M['bstar']).sum(1)
den_pt = float(np.log(P['bstar'] / P['table']).sum()); den_b = np.log(M['bstar'] / M['table']).sum(1)
lo, hi = np.quantile(d_b, [0.025, 0.975]); den_lo, den_hi = np.quantile(den_b, [0.025, 0.975])
r_pt = float(np.log(P['D_A'] / P['bstar']).sum() / np.log(P['table'] / P['bstar']).sum())
r_b = np.log(M['D_A'] / M['bstar']).sum(1) / np.log(M['table'] / M['bstar']).sum(1)
H1 = dict(delta=d_pt, ci95=[float(lo), float(hi)], table_gain_log=den_pt, table_gain_ci95=[float(den_lo), float(den_hi)],
          r=r_pt, r_ci95=[float(v) for v in np.quantile(r_b, [0.025, 0.975])], decision=h1_decision(lo, hi, den_lo),
          contrib={str(r): dict(log_DA_over_bstar=float(np.log(P['D_A'][j] / P['bstar'][j])),
                                log_table_over_bstar=float(np.log(P['table'][j] / P['bstar'][j]))) for j, r in enumerate(RH)})
sec = {
    'H2': ('D_A', 'bstar', RH, 1.0),
    'H3': ('D_A', 'Gw', [r for r in RH if r <= 0.003], 1.05),
    'H4': ('D_A', 'G1024', [r for r in RH if r >= 0.1], 1.05),
    'H5': ('D_A', 'table', [0.002, 0.05], 1.05),
}
res = {}
for h, (a, b, cols, line) in sec.items():
    gb = gm(M[a], M[b], cols); res[h] = dict(ratio=float(gm(P[a], P[b], cols)), line=line, rho=cols,
                                           p=float(np.mean(gb >= line)), _gb=gb)
order = sorted(res, key=lambda h: res[h]['p']); m = len(order); stop = False
for k, h in enumerate(order):
    alpha = 0.05 / (m - k)
    res[h]['holm_alpha'] = alpha
    res[h]['upper_bound'] = float(np.quantile(res[h]['_gb'], 1 - alpha))
    res[h]['supported'] = (not stop) and res[h]['p'] < alpha
    if not res[h]['supported']:
        stop = True
for h in res:
    del res[h]['_gb']
desc = {a: dict(gm_vs_bstar=float(gm(P[a], P['bstar'], RH)), per_rho={str(r): float(P[a][j] / P['bstar'][j]) for j, r in enumerate(RH)})
        for a in ARMS}
out = dict(N=N, H1=H1, secondary=res, descriptive=desc, b_distribution=bdist,
           seed_mean={a: {str(r): float(P[a][j]) for j, r in enumerate(RH)} for a in ARMS},
           zero_regret_counts={a: int((Rm[a] == 0).sum()) for a in ARMS})
json.dump(out, open(R + '/eval_summary.json', 'w'), indent=1)
print(json.dumps(dict(H1=H1['decision'], delta=H1['delta'], ci=H1['ci95'], r=H1['r'],
                      sec={h: (res[h]['ratio'], res[h]['p'], res[h]['supported']) for h in res})))
