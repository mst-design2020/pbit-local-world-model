"""T2a (plan plans/dw/t2/PLAN_T2a_v1.md, v1.3.1) confirmatory analysis, run once after all evaluation files exist.
Args: N SEED0 NB BSEED [replacement seed list]  (plan: 192 2601 20000 20270201).
Arms (section 3): Etab, Ebs, EpTtab, Stab, Ttab, Tbs; 8 rho from results/dw/ex2/frozen.json; kappa / calibration from
results/dw/t2/frozen_t2.json (stage 0). Each seed is one block of 8 rho x 6 arms; bootstrap resamples whole blocks.
Primary: G = geometric mean over rho of (seed-mean regret Etab / seed-mean regret Ebs); two-sided 95% percentile
interval: supported if 97.5th percentile < 1, not supported if 2.5th percentile > 1, otherwise inconclusive; 0.95 flags.
Descriptive (same bootstrap): per-rho Etab/Ebs; cost of estimation Etab/Ttab, Ebs/Tbs, Etab/Tbs; EpTtab/Ebs and
Etab/EpTtab (not an exact decomposition); Ttab/Tbs; Stab/Etab overall and by half (days 0-499 from 2*Rmean-R2,
days 500-999 from R2: daily regret is not stored, so the halves stand for 'early' and 'late'); estimator:
median |log(rho_hat/rho)| at days 100/300/999 and coverage of the 90% interval (frozen kappa, relabelled grid), share of
days t >= DW_WARM on which the estimated median looks up a different table entry than the true rho (Etab), estimator
time; observation bias as in stage 0. Stops on any missing file, any setting mismatch, any zero or non-finite
seed-mean ratio. Writes results/dw/t2/summary.json."""
import json, os, subprocess, sys
import numpy as np
from ex2stats import boot_idx
from t2est import table_b, load_frozen
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..', 'results', 'dw')
fz, TR, TB, BSTAR, WARM = load_frozen()
RH = [float(r) for r in sorted(fz['table'], key=float)]
F2 = json.load(open(os.path.join(ROOT, 't2', 'frozen_t2.json')))
N, SEED0, NB, BSEED = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SEEDS = list(range(SEED0, SEED0 + N))
if len(sys.argv) > 5:
    SEEDS = [int(x) for x in sys.argv[5].split(',')]
    if len(SEEDS) != N or len(set(SEEDS)) != N or min(SEEDS) < SEED0 or any(2549 <= s < SEED0 for s in SEEDS):
        sys.exit('bad replacement seed list')
    base = set(range(SEED0, SEED0 + N)); extra = sorted(set(SEEDS) - base)
    if extra != list(range(SEED0 + N, SEED0 + N + len(extra))):   # plan: replacements taken in order from 2793
        sys.exit('replacement seeds must be the next ones in order after the base range')
SESOI = 0.95
EVAL = os.environ.get('T2_EVAL_DIR') or os.path.join(ROOT, 't2', 'eval')   # override only for the dry run
OUTF = os.environ.get('T2_EVAL_OUT') or os.path.join(ROOT, 't2', 'summary.json')
ARMS = {'Etab': ('est', 'tab_est'), 'Ebs': ('est', 'bstar'), 'EpTtab': ('est', 'tab_true'),
        'Stab': ('sample', 'tab_sample'), 'Ttab': ('true', 'tab_true'), 'Tbs': ('true', 'bstar')}

raw, rec, missing = {}, {}, []
for a, (pred, bm) in ARMS.items():
    for r in RH:
        for i in SEEDS:
            f = os.path.join(EVAL, '%s_r%g_i%d.json' % (a, r, i))
            if not os.path.exists(f):
                missing.append(f); continue
            d = json.load(open(f))
            if d['inst'] != i or abs(d['rho'] - r) > 1e-12 or d['T'] != 1000 or list(d['methods']) != ['WGT1024g']:
                sys.exit('mismatch ' + f)
            m = d['methods']['WGT1024g']; env = m['t2']['env']
            if env['DW_T2_PRED'] != pred or env['DW_T2_B'] != bm or env.get('DW_T2_PRED_K') not in (None, '1') \
                    or env.get('DW_T2_TAB_K') not in (None, '1') or env.get('DW_T2_GRIDK') not in (None, '49') \
                    or env.get('DW_T2_WIDEN') not in (None, '1') or env.get('DW_T2_KAPPAS') not in (None, '1,2,4,8,16,32'):
                sys.exit('arm setting mismatch ' + f)
            if pred != 'true' and (env['DW_T2_KAPPA'] != F2['kappa'] or env['DW_T2_CAL'] != F2['cal']):
                sys.exit('kappa/calibration mismatch ' + f)
            if m['t2']['bstar'] != BSTAR or m['t2']['warm'] != WARM:
                sys.exit('b*/warm mismatch ' + f)
            raw[(a, r, i)] = m['Rmean']
            if a in ('Etab', 'Ebs', 'EpTtab', 'Stab'):
                rec[(a, r, i)] = m['t2']
if missing:
    sys.exit('missing %d files (rerun, or replace seeds per plan), first: %s' % (len(missing), missing[0]))
X = {a: np.array([[raw[(a, r, i)] for r in RH] for i in SEEDS]) for a in ARMS}
idx = boot_idx(np.random.RandomState(BSEED), N, NB)


def logratio(A, B, ix=None):
    a = A if ix is None else A[ix]; b = B if ix is None else B[ix]
    with np.errstate(divide='ignore', invalid='ignore'):
        L = np.log(a.mean(-2) / b.mean(-2))
    if (~np.isfinite(L)).any():
        sys.exit('zero or non-finite seed-mean ratio')
    return L


def est(A, B):
    g = float(np.exp(logratio(A, B).mean(-1))); gb = np.exp(logratio(A, B, idx).mean(-1))
    per = np.exp(logratio(A, B)); perb = np.exp(logratio(A, B, idx))
    return dict(G=g, ci95=[float(np.quantile(gb, .025)), float(np.quantile(gb, .975))],
                per_rho={'%g' % r: dict(ratio=float(per[j]), ci95=[float(np.quantile(perb[:, j], .025)),
                                                                     float(np.quantile(perb[:, j], .975))])
                         for j, r in enumerate(RH)})


def decide(lo, hi):
    return 'supported' if hi < 1 else ('not supported' if lo > 1 else 'inconclusive')


P = est(X['Etab'], X['Ebs'])
P['decision'] = decide(*P['ci95'])
P['upper_below_sesoi'] = P['ci95'][1] < SESOI
P['lower_above_sesoi'] = P['ci95'][0] > SESOI
P['ci_contains_sesoi_and_1'] = P['ci95'][0] <= SESOI and P['ci95'][1] >= 1
desc = {k: est(X[a], X[b]) for k, (a, b) in dict(
    cost_Etab_over_Ttab=('Etab', 'Ttab'), cost_Ebs_over_Tbs=('Ebs', 'Tbs'), cost_Etab_over_Tbs=('Etab', 'Tbs'),
    EpTtab_over_Ebs=('EpTtab', 'Ebs'), Etab_over_EpTtab=('Etab', 'EpTtab'), Ttab_over_Tbs=('Ttab', 'Tbs'),
    Stab_over_Etab=('Stab', 'Etab')).items()}

# estimator descriptives (frozen kappa, relabelled grid)
kap = str(float(F2['kappa']))                      # record keys are str(float kappa)
cal = None if F2['cal'] == 'none' else tuple(float(v) for v in F2['cal'].replace(':', ',').split(','))
estd = {}
for a in ('Etab', 'Ebs', 'EpTtab', 'Stab'):
    out = {}
    for r in RH:
        errs = {d: [] for d in (100, 300, 999)}; cov = []; wrong = []; sec = []
        for i in SEEDS:
            v = rec[(a, r, i)]; lr = np.array(v['grid_lr']); lab = lr if cal is None else cal[0] + cal[1] * lr
            kq = np.array(v['kq'][kap]) if kap in v['kq'] else None
            med = np.log(np.array(v['med']))
            for d in errs:
                errs[d].append(abs(med[d] - np.log(r)))
            if kq is not None:
                lo, hi = lab[kq[300:, 1]], lab[kq[300:, 2]]
                cov.append(float(np.mean((lo <= np.log(r) + 1e-12) & (np.log(r) <= hi + 1e-12))))
            tb_true = table_b(r, TR, TB)
            wrong.append(float(np.mean([table_b(float(np.exp(x)), TR, TB) != tb_true for x in med[WARM - 1:-1]])))
        out['%g' % r] = dict(median_abs_log_err={str(d): float(np.median(e)) for d, e in errs.items()},
                             coverage90_from_day300=float(np.mean(cov)) if cov else None,
                             wrong_table_entry_share=float(np.mean(wrong)))
    estd[a] = out
sec = float(np.mean([v['est_sec'] for v in rec.values()]))


halves = {}
for a in ('Stab', 'Etab'):
    R2 = np.array([[json.load(open(os.path.join(EVAL, '%s_r%g_i%d.json' % (a, r, i))))['methods']
                    ['WGT1024g']['R2'] for r in RH] for i in SEEDS])
    halves[a] = (2 * X[a] - R2, R2)
for nm, j in (('first', 0), ('second', 1)):     # descriptive: skipped (None) if a half has a zero or negative seed mean
    A, B = halves['Stab'][j], halves['Etab'][j]
    ok = all((A[ix].mean(-2) > 0).all() and (B[ix].mean(-2) > 0).all() for ix in (np.arange(N), idx))
    desc['Stab_over_Etab_%s_half' % nm] = est(A, B) if ok else None


commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=HERE, capture_output=True, text=True).stdout.strip()
dirty = subprocess.run(['git', 'status', '--porcelain', '--', '.'], cwd=HERE, capture_output=True, text=True).stdout.strip()
summ = dict(args=sys.argv[1:], seeds=[SEEDS[0], SEEDS[-1]], n=N, kappa=F2['kappa'], cal=F2['cal'], primary=P,
            descriptive=desc, estimator=estd, estimator_sec_per_run=sec, zero_regret_counts={
                a: int(sum(raw[(a, r, i)] == 0 for r in RH for i in SEEDS)) for a in ARMS},
            code_commit=commit, code_dir_dirty=bool(dirty))
summ['dry_run'] = bool(os.environ.get('T2_EVAL_DIR'))
json.dump(summ, open(OUTF, 'w'), indent=1)
print(json.dumps(dict(G=P['G'], ci95=P['ci95'], decision=P['decision'],
                      **{k: (v['G'], v['ci95']) for k, v in desc.items()}), indent=1))
