"""T2a stage 0 (plan plans/dw/t2/PLAN_T2a_v1.md section 5): tuning on seeds 2501-2548, not used for judgement.
0a: calibration per kappa, then kappa, from the estimator records of the arms Ebs and Etab (kappa=1, no calibration,
    both arms pooled); records: median / 5% / 95% grid indices per day for every kappa candidate.
    Calibration (per kappa): least squares log rho_true = c0 + c1 log rho_hat over days t >= DAY0; 2-fold cross-validation
    by seed halves (first 24 / last 24): apply if the mean |log(rho_hat/rho)| on the held-out half, averaged over both
    folds, is smaller with calibration than without, and c1 > 0 in the full fit (refit on all 48 seeds).
    kappa: after its own calibration, minimise over kappa the maximum over rho of |coverage_rho - 0.9| of the 90%
    interval (relabelled grid), days t >= DAY0; ties -> smaller kappa.
0b: G_k (prediction-only) = geometric mean over rho of seed-mean regret PkTtab_k / PkTbs_k; table-only TkTtab_k / Tbs;
    baseline Ttab / Tbs.  Descriptive only.
Writes results/dw/t2/stage0_summary.json and results/dw/t2/frozen_t2.json (kappa, cal).
usage: analyze_t2_stage0.py [DAY0=300] [TARGET=0.9]"""
import json, os, sys, glob, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get('T2_S0_DIR') or os.path.join(HERE, '..', '..', 'results', 'dw', 't2', 'stage0')   # override only for tests
fz = json.load(open(os.path.join(HERE, '..', '..', 'results', 'dw', 'ex2', 'frozen.json')))
RHOS = sorted(float(r) for r in fz['table'])
SEEDS = list(range(2501, 2549)) if not os.environ.get('T2_S0_TESTSEEDS') else [int(v) for v in os.environ['T2_S0_TESTSEEDS'].split(',')]
DAY0 = int(sys.argv[1]) if len(sys.argv) > 1 else 300
TARGET = float(sys.argv[2]) if len(sys.argv) > 2 else 0.9
KS = ['0.25', '0.5', '0.7071067811865476', '1.4142135623730951', '2', '4']


def load(name, r, i):
    p = os.path.join(D, '%s_r%g_i%d.json' % (name, r, i))
    if not os.path.exists(p):
        raise SystemExit('missing ' + p)
    return list(json.load(open(p))['methods'].values())[0]


def regret_ratio(num, den):
    lg = []
    per = {}
    for r in RHOS:
        a = np.mean([load(num, r, i)['Rmean'] for i in SEEDS]); b = np.mean([load(den, r, i)['Rmean'] for i in SEEDS])
        if not (a > 0 and b > 0):
            raise SystemExit('zero seed-mean regret %s %s %g' % (num, den, r))
        per['%g' % r] = a / b; lg.append(np.log(a / b))
    return float(np.exp(np.mean(lg))), per


# ---------------- 0a
rec = {}   # (arm, r, i) -> t2 record
for arm in ('Ebs', 'Etab'):
    for r in RHOS:
        for i in SEEDS:
            rec[(arm, r, i)] = load(arm, r, i)['t2']
any_rec = next(iter(rec.values()))
lr = np.array(any_rec['grid_lr']); kappas = list(any_rec['kq'].keys())
for v in rec.values():
    if v['env']['DW_T2_KAPPA'] not in (None, '1') or v['env']['DW_T2_CAL'] not in (None, 'none'):
        raise SystemExit('stage 0a must run with kappa=1, no calibration')


def rows(kap, seeds):
    """per (arm, rho, seed, day >= DAY0): true log rho, median, lo, hi labels (uncalibrated), obs fraction."""
    out = []
    for (arm, r, i), v in rec.items():
        if i not in seeds:
            continue
        q = np.array(v['kq'][kap])[DAY0:]
        of = np.array(v['obsfrac'])[DAY0:]
        med_of = np.median(v['obsfrac'])
        out.append(np.column_stack([np.full(len(q), np.log(r)), lr[q[:, 0]], lr[q[:, 1]], lr[q[:, 2]],
                                    (of > med_of).astype(float)]))
    return np.vstack(out)


def fit(X):
    A = np.column_stack([np.ones(len(X)), X[:, 1]])
    c, *_ = np.linalg.lstsq(A, X[:, 0], rcond=None)
    return float(c[0]), float(c[1])


def err(X, c):
    m = X[:, 1] if c is None else c[0] + c[1] * X[:, 1]
    return float(np.mean(np.abs(m - X[:, 0])))


def coverage(X, c):
    lo, hi = (X[:, 2], X[:, 3]) if c is None else (c[0] + c[1] * X[:, 2], c[0] + c[1] * X[:, 3])
    return (lo <= X[:, 0] + 1e-12) & (X[:, 0] <= hi + 1e-12)


h1, h2 = SEEDS[:len(SEEDS) // 2], SEEDS[len(SEEDS) // 2:]
k_res = {}
for kap in kappas:
    Xa, X1, X2 = rows(kap, SEEDS), rows(kap, h1), rows(kap, h2)
    cv_cal = 0.5 * (err(X2, fit(X1)) + err(X1, fit(X2)))
    cv_raw = 0.5 * (err(X2, None) + err(X1, None))
    cf = fit(Xa)
    use = (cv_cal < cv_raw) and cf[1] > 0
    c = cf if use else None
    cov = coverage(Xa, c)
    per = {}
    for r in RHOS:
        m = np.isclose(Xa[:, 0], np.log(r))
        per['%g' % r] = float(cov[m].mean())
    hi_of = Xa[:, 4] > 0.5
    k_res[kap] = dict(cv_err_cal=cv_cal, cv_err_raw=cv_raw, fit_full=cf, calibrate=bool(use), cal=c,
                      coverage_per_rho=per, coverage_all=float(cov.mean()),
                      coverage_high_obs_days=float(cov[hi_of].mean()) if hi_of.any() else None,
                      coverage_low_obs_days=float(cov[~hi_of].mean()) if (~hi_of).any() else None,
                      max_dev=float(max(abs(v - TARGET) for v in per.values())),
                      err_after=err(Xa, c))
best = min(kappas, key=lambda k: (round(k_res[k]['max_dev'], 12), float(k)))
stab = {'%g' % r: min(kappas, key=lambda k: (abs(k_res[k]['coverage_per_rho']['%g' % r] - TARGET), float(k)))
        for r in RHOS}


def day_err(day, kap='1.0'):   # record keys are str(float kappa)
    out = {}
    for r in RHOS:
        e = [abs(lr[rec[(arm, r, i)]['kq'][kap][day][0]] - np.log(r)) for arm in ('Ebs', 'Etab') for i in SEEDS]
        out['%g' % r] = float(np.median(e))
    return out


# observation bias (Ebs and Etab, pooled): difference to prior-only log loss, by difficulty quartile
qd = np.array(any_rec['qdiff']); qs = np.quantile(qd, [0.25, 0.5, 0.75]); strat = np.searchsorted(qs, qd, side='right')
ob = {}
for r in RHOS:
    s = np.zeros((2, 4)); n = np.zeros((2, 4)); sw = np.zeros(4); nw = np.zeros(4); never = []; of = []
    for arm in ('Ebs', 'Etab'):
        for i in SEEDS:
            v = rec[(arm, r, i)]; ds = np.array(v['dsum']); dc = np.array(v['dcnt']); no = np.array(v['nobs'])
            never.append(int((no == 0).sum())); of.append(float(np.mean(v['obsfrac'])))
            for g in range(2):
                for k in range(4):
                    m = strat == k
                    s[g, k] += ds[g, m].sum(); n[g, k] += dc[g, m].sum()
            for k in range(4):
                m = (strat == k) & (dc[0] > 0)
                sw[k] += (no[m] * ds[0, m] / dc[0, m]).sum(); nw[k] += no[m].sum()
    ob['%g' % r] = dict(obs_fraction=float(np.mean(of)), never_observed_edges=float(np.mean(never)),
                        observed_minus_prior=[float(v) for v in s[0] / np.maximum(n[0], 1)],
                        unobserved_minus_prior=[float(v) for v in s[1] / np.maximum(n[1], 1)],
                        observed_minus_prior_countweighted=[float(v) for v in sw / np.maximum(nw, 1)])

# ---------------- 0b
b0 = regret_ratio('Ttab', 'Tbs')
pk = {k: regret_ratio('PkTtab' + k, 'PkTbs' + k) for k in KS}
tk = {k: regret_ratio('TkTtab' + k, 'Tbs') for k in KS}
ests = {k: regret_ratio(a, 'Ebs') for k, a in (('Etab_over_Ebs', 'Etab'),)}

commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=HERE, capture_output=True, text=True).stdout.strip()
dirty = subprocess.run(['git', 'status', '--porcelain', '--', '.'], cwd=HERE, capture_output=True, text=True).stdout.strip()
summ = dict(test_mode=bool(os.environ.get('T2_S0_DIR')), DAY0=DAY0, TARGET=TARGET, seeds=[SEEDS[0], SEEDS[-1]], kappa_results=k_res, kappa_chosen=best,
            kappa_best_per_rho=stab, median_abs_log_err_kappa1={d: day_err(d) for d in (100, 300, 999) if d < len(any_rec['obsfrac'])},
            obs_bias=ob, obs_strata_cuts=[float(v) for v in qs],
            stage0b=dict(baseline_Ttab_over_Tbs=b0, prediction_only=pk, table_only=tk),
            stage0a_regret_descriptive=ests, code_commit=commit, code_dir_dirty=bool(dirty))
out = os.environ.get('T2_S0_OUT') or os.path.join(HERE, '..', '..', 'results', 'dw', 't2')
json.dump(summ, open(os.path.join(out, 'stage0_summary.json'), 'w'), indent=1)
c = k_res[best]['cal']
json.dump(dict(kappa='%g' % float(best), cal='none' if c is None else '%r:%r' % (c[0], c[1]), from_commit=commit),
          open(os.path.join(out, 'frozen_t2.json'), 'w'), indent=1)
print(json.dumps(dict(kappa=best, cal=c, max_dev=k_res[best]['max_dev'], b0=b0[0],
                      pk={k: v[0] for k, v in pk.items()}, tk={k: v[0] for k, v in tk.items()},
                      etab_over_ebs=ests['Etab_over_Ebs'][0]), indent=1))
