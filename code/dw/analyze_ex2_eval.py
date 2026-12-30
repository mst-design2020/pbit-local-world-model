"""EX2 (plan v10) confirmatory analysis, run once after all evaluation files exist.
Seeds 2101 .. 2100+N (N from results/dw/ex2/power_summary_v10.json), 8 rho, arms from frozen.json.
Primary H1 (v10, was secondary H2 in v9): G = geometric mean over the 8 rho of (seed-mean D_A / seed-mean b*), paired seed
bootstrap (seeds resampled jointly across rho and arms), 20000 resamples, seed 20261231, two-sided 95%: supported if
the 97.5th percentile < 1, not supported (D_A worse) if the 2.5th percentile > 1, otherwise inconclusive. Also
reported, not a test: whether the 97.5th percentile is below 0.95 (smallest effect of interest, 5% as in plan v9).
Secondary H3-H5 (as in v9): one-sided bootstrap p, Holm over the three at 0.05, one-sided upper bounds (numpy quantile method 'higher', so an upper bound is below the line exactly when p is below its level) at the
Holm-adjusted level. Always reported, descriptive only in v10: the v9 primary (fraction recovered r and Delta).
v9 primary: Delta = sum_rho log(mean D_A / mean b*) - 0.5 sum_rho log(mean table / mean b*); paired seed bootstrap
(seeds resampled jointly across rho and arms), 20000 resamples, seed 20261231; supported if the 97.5th percentile of
Delta < 0, not supported if the 2.5th percentile > 0, otherwise inconclusive; undetermined if the 2.5th percentile
of sum_rho log(mean b* / mean table) <= 0. A seed missing any arm at any rho is dropped from every judgement and listed. Stops on any mismatch of seeds, rho
or T, of the recorded rule settings of D and BoB (all DW_ variables), or of the recorded block length of the fixed arms. Writes results/dw/ex2/eval_summary.json."""
import json, os, re, sys
import numpy as np
from ex2stats import boot_idx, h1_decision
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/dw/ex2')
fz = json.load(open(R + '/frozen.json')); pw = json.load(open(R + '/power_summary_v10.json'))
if not pw['run_eval']:
    sys.exit('stage 2 was not to be run')
N = int(pw['N']); SEEDS = list(range(2101, 2101 + N)); RH = [float(r) for r in fz['table']]
ARMS = ['D_A', 'D_B', 'D_C', 'D_D', 'table', 'bstar', 'G1024', 'Gw', 'BoB']
NB, SEED = 20000, 20261231
EXPECT = {a: dict(DW_HLONG_CAP=fz['DW_HLONG_CAP'], DW_WARM=fz['DW_WARM'], DW_BSTAR=fz['bstar'],
                 **{k: v for k, v in fz['rules'][a].items() if k.startswith('DW_')}) for a in ARMS if a.startswith('D_')}
EXPECT['BoB'] = dict(DW_CUE='BOB', DW_T=1000)


def fixed_b(a, r):
    return {'bstar': fz['bstar'], 'G1024': 1024, 'Gw': 16}.get(a) or fz['table'][str(r)]


def same(x, v):
    try:
        return abs(float(x) - float(v)) <= 1e-9 * max(1.0, abs(float(v)))
    except (TypeError, ValueError):
        return str(x) == str(v)


raw, missing = {}, []
for a in ARMS:
    for r in RH:
        for i in SEEDS:
            f = '%s/eval/%s_r%g_i%d.json' % (R, a, r, i)
            if not os.path.exists(f):
                missing.append(f); continue
            d = json.load(open(f))
            if d['inst'] != i or abs(d['rho'] - r) > 1e-12 or d['T'] != 1000:
                sys.exit('mismatch ' + f)
            m = list(d['methods'].values())[0]
            if a in EXPECT:
                env = m['ex2']['env']
                for k, v in EXPECT[a].items():
                    if not same(env.get(k), v):
                        sys.exit('setting mismatch %s %s' % (f, k))
            else:
                b = fixed_b(a, r)
                ok = ('WG1024g' in d['methods']) if b >= 1024 else same(m.get('env', {}).get('DW_WIN'), b)
                if not ok:
                    sys.exit('block length mismatch ' + f)
            raw[(a, r, i)] = m
drop = sorted({int(re.search(r'_i(\d+)\.json$', f).group(1)) for f in missing})
SEEDS = [i for i in SEEDS if i not in drop]; N = len(SEEDS)
if N < 2:
    sys.exit('too few complete seeds')
Rm = {a: np.array([[raw[(a, r, i)]['Rmean'] for r in RH] for i in SEEDS]) for a in ARMS}
bdist = {}
for a in [x for x in ARMS if x.startswith('D_')]:
    bdist[a] = {}
    for r in RH:
        v, c = np.unique(np.concatenate([raw[(a, r, i)]['ex2']['b'] for i in SEEDS]), return_counts=True)
        bdist[a][str(r)] = dict(counts={str(int(x)): int(y) for x, y in zip(v, c)},
                                mean_abs_log2_dist_to_table=float(np.sum(c * np.abs(np.log2(v) - np.log2(fz['table'][str(r)]))) / c.sum()))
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
g_b = gm(M['D_A'], M['bstar'], RH); g_lo, g_hi = [float(v) for v in np.quantile(g_b, [0.025, 0.975])]
H1 = dict(G=float(gm(P['D_A'], P['bstar'], RH)), ci95=[g_lo, g_hi],
          decision='supported' if g_hi < 1 else ('not supported' if g_lo > 1 else 'inconclusive'),
          upper_below_sesoi_0p95=bool(g_hi < 0.95),
          per_rho={str(r): dict(ratio=float(P['D_A'][j] / P['bstar'][j]), diff=float(P['D_A'][j] - P['bstar'][j]))
                   for j, r in enumerate(RH)})
v9H1 = dict(delta=d_pt, ci95=[float(lo), float(hi)], table_gain_log=den_pt, table_gain_ci95=[float(den_lo), float(den_hi)],
          r=r_pt, r_ci95=[float(v) for v in np.quantile(r_b, [0.025, 0.975])], decision=h1_decision(lo, hi, den_lo),
          contrib={str(r): dict(log_DA_over_bstar=float(np.log(P['D_A'][j] / P['bstar'][j])),
                                log_table_over_bstar=float(np.log(P['table'][j] / P['bstar'][j]))) for j, r in enumerate(RH)})
sec = {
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
    res[h]['upper_bound'] = float(np.quantile(res[h]['_gb'], 1 - alpha, method='higher'))  # 'higher': below line iff p below alpha
    res[h]['supported'] = (not stop) and res[h]['p'] < alpha
    if not res[h]['supported']:
        stop = True
for h in res:
    del res[h]['_gb']
desc = {a: dict(gm_vs_bstar=float(gm(P[a], P['bstar'], RH)), per_rho={str(r): float(P[a][j] / P['bstar'][j]) for j, r in enumerate(RH)})
        for a in ARMS}
out = dict(plan='v10', N=N, dropped_seeds=drop, n_missing_files=len(missing), H1=H1, v9_H1_descriptive=v9H1, secondary=res, descriptive=desc, b_distribution=bdist,
           seed_mean={a: {str(r): float(P[a][j]) for j, r in enumerate(RH)} for a in ARMS},
           zero_regret_counts={a: int((Rm[a] == 0).sum()) for a in ARMS})
json.dump(out, open(R + '/eval_summary.json', 'w'), indent=1)
print(json.dumps(dict(H1=H1['decision'], G=H1['G'], ci=H1['ci95'], v9_r=v9H1['r'], v9_decision=v9H1['decision'],
                      sec={h: (res[h]['ratio'], res[h]['p'], res[h]['supported']) for h in res})))
