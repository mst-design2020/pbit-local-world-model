"""T1 (plan PLAN_T1_v2.md, v2.2) confirmatory analysis, run once after all files exist.
Args: N SEED0 NB BSEED COLLAPSE_LINE COLLAPSE_MIN_RHO (values fixed in the plan, recorded in the output).
Seeds SEED0 .. SEED0+N-1, 8 rho from results/dw/ex2/frozen.json, rho_hat = geometric mean of that grid.
Primary: G_hat = geometric mean over rho of (seed-mean D_A / seed-mean bstar), both with the rho_hat belief.
Paired seed bootstrap (seeds resampled jointly across rho and arms), NB resamples, numpy seed BSEED, two-sided 95%:
supported if the 97.5th percentile < 1, not supported if the 2.5th percentile > 1, otherwise inconclusive (as EX2 H1);
plus the 0.95 flags. Descriptive (same bootstrap): G_true with the same three-way label,
harm of the wrong belief for each rule, interaction G_hat/G_true, per-rho ratios and differences (both
beliefs), the per-rho list ordered by |log(rho/rho_hat)|, G1024 and Gw against bstar, rule-b statistics for D_A and
D_A_true on days t >= DW_WARM (share at b=1, at b=1024, share of days whose b differs from the previous day, share of
the most frequent b; per seed, then averaged over seeds; 'collapsed' if b=1 plus b=1024 share or the most-frequent
share reaches COLLAPSE_LINE), zero-regret counts. Stops on: any mismatch of seed, rho, T, rho_hat, rule settings or
block length; any missing file; any zero or non-finite seed-mean ratio (in the estimate or any resample).
No seed is dropped: any missing file stops the analysis (rerun, or replace per plan with an explicit seed list as 7th arg).
Exploratory: log G_true(T1) - log G(EX2) with an interval from independent bootstraps (seed BSEED+1 for EX2). Writes results/dw/t1/summary.json."""
import json, math, os, subprocess, sys
import numpy as np
from ex2stats import boot_idx
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/dw')
fz = json.load(open(ROOT + '/ex2/frozen.json'))
RH = [float(r) for r in fz['table']]
RHO_HAT = math.exp(sum(math.log(r) for r in RH) / len(RH))
# numbers fixed in the plan, passed as arguments: N SEED0 NB BSEED COLLAPSE_LINE COLLAPSE_MIN_RHO
N, SEED0, NB, BSEED = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
CLINE, CMIN = float(sys.argv[5]), int(sys.argv[6])
SEEDS = list(range(SEED0, SEED0 + N))
if len(sys.argv) > 7:                               # replacement seeds per plan section 4 (only if a seed failed 3 reruns)
    SEEDS = [int(x) for x in sys.argv[7].split(',')]
    if len(SEEDS) != N or len(set(SEEDS)) != N:
        sys.exit('seed list must have N distinct seeds')
    if min(SEEDS) < SEED0:                          # plan range is SEED0..SEED0+N-1, replacements from SEED0+N up
        sys.exit('replacement seeds must come from the plan range or above it')
ARMS = ['D_A', 'bstar', 'G1024', 'Gw', 'D_A_true', 'bstar_true']
T_DAYS, B_REF_LONG, B_REF_SHORT = 1000, 1024, 16   # plan section 2/3 (same as EX2)
SESOI = 0.95                                       # plan section 5 (same as EX2)
RULE = dict(DW_HLONG_CAP=fz['DW_HLONG_CAP'], DW_WARM=fz['DW_WARM'], DW_BSTAR=fz['bstar'],
            **{k: v for k, v in fz['rules']['D_A'].items() if k.startswith('DW_')})
WARM = int(fz['DW_WARM'])
EX2_SUM = json.load(open(ROOT + '/ex2/eval_summary.json'))


def same(x, v):
    try:
        return abs(float(x) - float(v)) <= 1e-9 * max(1.0, abs(float(v)))
    except (TypeError, ValueError):
        return str(x) == str(v)


raw, bs_ends, missing = {}, {}, []
for a in ARMS:
    base, hat = a.replace('_true', ''), not a.endswith('_true')
    for r in RH:
        for i in SEEDS:
            f = '%s/t1/eval/%s_r%g_i%d.json' % (ROOT, a, r, i)
            if not os.path.exists(f):
                missing.append(f); continue
            d = json.load(open(f))
            if d['inst'] != i or abs(d['rho'] - r) > 1e-12 or d['T'] != T_DAYS:
                sys.exit('mismatch ' + f)
            if not same(d.get('rho_hat'), RHO_HAT if hat else r):
                sys.exit('rho_hat mismatch ' + f)
            m = list(d['methods'].values())[0]
            if base == 'D_A':
                env = m['ex2']['env']
                for k, v in RULE.items():
                    if not same(env.get(k), v):
                        sys.exit('setting mismatch %s %s' % (f, k))
                ball = np.array(m['ex2']['b']); b = ball[WARM:]; vals, cnt = np.unique(b, return_counts=True)
                bs_ends[(a, r, i)] = dict(b1=float(np.mean(b == 1)), b1024=float(np.mean(b == B_REF_LONG)),
                                          change=float(np.mean(b != ball[WARM - 1:-1])), mode_share=float(cnt.max() / len(b)))
            else:
                bb = {'bstar': fz['bstar'], 'G1024': B_REF_LONG, 'Gw': B_REF_SHORT}[base]
                ok = ('WG1024g' in d['methods']) if bb >= B_REF_LONG else same(m.get('env', {}).get('DW_WIN'), bb)
                if not ok:
                    sys.exit('block length mismatch ' + f)
            raw[(a, r, i)] = m['Rmean']
drop = sorted({i for i in SEEDS for a in ARMS for r in RH if (a, r, i) not in raw})
if drop:                                            # plan section 4: no dropping; rerun or replace, then analyse
    sys.exit('incomplete seeds (rerun or replace per plan): %s' % drop)
keep = list(SEEDS)
X = {a: np.array([[raw[(a, r, i)] for r in RH] for i in keep]) for a in ARMS}   # (seed, rho)
idx = boot_idx(np.random.RandomState(BSEED), len(keep), NB)


def logratio(num, den, ix=None):
    a = X[num] if ix is None else X[num][ix]; b = X[den] if ix is None else X[den][ix]
    with np.errstate(divide='ignore', invalid='ignore'):
        L = np.log(a.mean(-2) / b.mean(-2))            # (..., rho)
    bad = int((~np.isfinite(L)).sum())
    if bad:
        sys.exit('zero or non-finite seed-mean ratio %s/%s (%d cells)' % (num, den, bad))
    return L


def gm(num, den, ix=None):
    return np.exp(logratio(num, den, ix).mean(-1))


NONFINITE = {}


def decide(lo, hi):
    return 'supported' if hi < 1 else ('not supported' if lo > 1 else 'inconclusive')


def est(num, den):
    g = float(gm(num, den)); gb = gm(num, den, idx)    # logratio() stops on any zero or non-finite ratio
    NONFINITE['%s/%s' % (num, den)] = 0
    return dict(G=g, ci95=[float(np.quantile(gb, .025)), float(np.quantile(gb, .975))]), gb


H, gbh = est('D_A', 'bstar')
H['decision'] = decide(*H['ci95'])
H['upper_below_sesoi'] = H['ci95'][1] < SESOI          # 5% or more gain
H['lower_above_sesoi'] = H['ci95'][0] > SESOI          # no 5% gain
H['ci_contains_sesoi_and_1'] = H['ci95'][0] <= SESOI and H['ci95'][1] >= 1
desc = {}
for k, (n_, d_) in dict(G_true=('D_A_true', 'bstar_true'), harm_D_A=('D_A', 'D_A_true'), harm_bstar=('bstar', 'bstar_true'),
                        G1024_vs_bstar=('G1024', 'bstar'), Gw_vs_bstar=('Gw', 'bstar')).items():
    desc[k], _ = est(n_, d_)
desc['G_true']['decision'] = decide(*desc['G_true']['ci95'])
_, gbt = est('D_A_true', 'bstar_true')
# exploratory replication check: log G_true(T1) - log G(EX2), independent seed sets, independent bootstraps
ex2_seeds = range(2101, 2101 + int(EX2_SUM['N']))
E2 = {a: np.array([[list(json.load(open('%s/ex2/eval/%s_r%g_i%d.json' % (ROOT, a, r, i)))['methods'].values())[0]['Rmean']
                    for r in RH] for i in ex2_seeds]) for a in ('D_A', 'bstar')}
ie2 = boot_idx(np.random.RandomState(BSEED + 1), len(ex2_seeds), NB)
with np.errstate(divide='ignore', invalid='ignore'):
    le2 = np.log(E2['D_A'].mean(0) / E2['bstar'].mean(0)).mean()
    le2b = np.log(E2['D_A'][ie2].mean(1) / E2['bstar'][ie2].mean(1)).mean(1)
if not (np.isfinite(le2) and np.isfinite(le2b).all()):
    sys.exit('non-finite EX2 ratio')
dlog = np.log(gbt) - le2b
desc['replication_logdiff_Gtrue_minus_EX2'] = dict(est=float(math.log(desc['G_true']['G']) - le2),
                                                   ci95=[float(np.quantile(dlog, .025)), float(np.quantile(dlog, .975))],
                                                   EX2_G_recomputed=float(math.exp(le2)), EX2_G_reported=EX2_SUM['H1']['G'])
if abs(math.exp(le2) - EX2_SUM['H1']['G']) > 1e-9:
    sys.exit('EX2 G recomputed does not match the reported value')
inter = gbh / gbt
desc['interaction_Ghat_over_Gtrue'] = dict(G=float(H['G'] / desc['G_true']['G']),
                                           ci95=[float(np.quantile(inter, .025)), float(np.quantile(inter, .975))])
per_rho = {}
for j, r in enumerate(RH):
    def rr(n_, d_):
        v = float(np.exp(logratio(n_, d_)[j]))
        b = np.exp(logratio(n_, d_, idx)[:, j])
        return dict(ratio=v, ci95=[float(np.quantile(b, .025)), float(np.quantile(b, .975))])
    col = {}
    for a in ('D_A', 'D_A_true'):
        col[a] = {k: float(np.mean([bs_ends[(a, r, i)][k] for i in keep])) for k in ('b1', 'b1024', 'change', 'mode_share')}
    col['D_A']['collapsed'] = bool(col['D_A']['b1'] + col['D_A']['b1024'] >= CLINE or col['D_A']['mode_share'] >= CLINE)
    per_rho['%g' % r] = dict(abs_log_mis=abs(math.log(r / RHO_HAT)), D_A_over_bstar_hat=rr('D_A', 'bstar'),
                             D_A_over_bstar_true=rr('D_A_true', 'bstar_true'),
                             diff_hat=float(X['D_A'][:, j].mean() - X['bstar'][:, j].mean()),
                             diff_true=float(X['D_A_true'][:, j].mean() - X['bstar_true'][:, j].mean()),
                             G1024_over_bstar_hat=rr('G1024', 'bstar'), Gw_over_bstar_hat=rr('Gw', 'bstar'), rule_b=col)
zero = {a: int((X[a] == 0).sum()) for a in ARMS}
by_mis = sorted(({'rho': r, **v} for r, v in per_rho.items()), key=lambda v: v['abs_log_mis'])
n_collapsed = sum(v['rule_b']['D_A']['collapsed'] for v in per_rho.values())
best_fixed = min(('bstar', 'G1024', 'Gw'), key=lambda a: float(np.exp(np.log(X[a].mean(0)).mean())))
try:
    _cwd = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=_cwd).decode().strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain', '--', '.'], cwd=_cwd).decode().strip())
except Exception:
    commit, dirty = None, None
out = dict(plan='T1', commit=commit, code_dir_dirty=dirty, args=dict(N=N, seed0=SEED0, NB=NB, BSEED=BSEED, collapse_line=CLINE,
           collapse_min_rho=CMIN), rho_hat=RHO_HAT, dropped_seeds=drop, n_missing_files=len(missing), seeds=SEEDS if len(sys.argv) > 7 else None,
           primary=H, descriptive=desc, per_rho=per_rho, per_rho_by_misspecification=by_mis,
           n_rho_collapsed=n_collapsed, read_as_fixed_b=n_collapsed >= CMIN,
           best_fixed_b_arm_hat=best_fixed, zero_regret_counts=zero, nonfinite_resamples=NONFINITE,
           seed_mean={a: {'%g' % r: float(X[a][:, j].mean()) for j, r in enumerate(RH)} for a in ARMS})
os.makedirs(ROOT + '/t1', exist_ok=True)
json.dump(out, open(ROOT + '/t1/summary.json', 'w'), indent=1)
print(json.dumps(dict(primary=H, G_true=desc['G_true'], interaction=desc['interaction_Ghat_over_Gtrue'])))
