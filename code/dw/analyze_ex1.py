"""EX1 (plan v7) analysis, run once on the evaluation set. Writes every interval and judgement of the plan.

usage: python analyze_ex1.py EVAL_DIR EVAL_CFG_JSON OUT_JSON
"""
import glob, json, os, sys
import numpy as np

ev, cfgf, out = sys.argv[1], sys.argv[2], sys.argv[3]
CFG = json.load(open(cfgf))
SEEDS = list(range(int(os.environ.get("EX1_SEED0", 1801)), int(os.environ.get("EX1_SEED1", 1993))))   # plan: 1801-1992; the override is for smoke tests only   # plan: N = 192
B, SEED = 20000, 20261228


MAIN = ['WG16g', 'WGd16g', 'WG1024g', 'WGw1024g', 'WGl1024g', 'WGs1024g', 'WG16', 'WG1024']


def load(rho):
    """main arms missing -> instance out of every judgement; WGc/WGe missing -> out of their ratios only."""
    D, envbad = {}, []
    for kind in ('main', 'gc', 'ge'):
        for f in glob.glob(os.path.join(ev, f'{kind}_r{rho}_i*.json')):
            J = json.load(open(f))
            # file name, rho, T and inst must agree with the plan; otherwise stop (plan: stop and investigate)
            fi = int(os.path.basename(f).split('_i')[1].split('.')[0])
            if fi != J['inst'] or abs(J['rho'] - float(rho)) > 1e-12 or J['T'] != 1000:
                raise SystemExit(f'inconsistent file {f}')
            for arm, m in J['methods'].items():
                env = m.get('env')
                if arm.startswith(('WGd', 'WGw', 'WGl', 'WGs', 'WGc', 'WGe')) and env is None:
                    raise SystemExit(f'no env record in {f} {arm}')
                if env is not None and (env['DW_WIN'] != '16' or env['DW_SHADOW'] != '1024'):
                    raise SystemExit(f'DW_WIN/DW_SHADOW mismatch in {f} {arm}')
            D.setdefault(J['inst'], {}).update(J['methods'])
    for i, m in D.items():                      # the recorded environment must match eval_cfg
        for arm, key in (('WGc1024g', 'DW_ISCALE'), ('WGe1024g', 'DW_EPS')):
            if arm in m and abs(float(m[arm]['env'][key]) - float(CFG[rho][key])) > 1e-9:
                envbad.append([i, arm])
    full = {i: m for i, m in D.items() if i in SEEDS and all(a in m for a in MAIN)}
    miss = dict(main=[i for i in SEEDS if i not in full],
                WGc1024g=[i for i in full if 'WGc1024g' not in full[i]],
                WGe1024g=[i for i in full if 'WGe1024g' not in full[i]])
    return full, miss, envbad, {i: m for i, m in D.items() if i in SEEDS}


def ratio_boot(M, insts, a, b):
    insts = [i for i in insts if a in M[i] and b in M[i]]
    x = np.array([M[i][a]['Rmean'] for i in insts]); y = np.array([M[i][b]['Rmean'] for i in insts])
    rs = np.random.RandomState(SEED); ix = rs.randint(len(insts), size=(B, len(insts)))
    den = y[ix].mean(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        num = x[ix].mean(1)
        r = np.where(den > 0, num / np.where(den > 0, den, 1), np.where(num > 0, np.inf, np.nan))  # 0 den: +inf, 0/0: nan
    undef = float(np.mean(np.isnan(r)))
    r_q = np.where(np.isfinite(r), r, np.finfo(float).max)   # +inf (and nan) rank above every line; quantiles stay finite
    q = lambda p: float(np.quantile(r_q, p))   # numpy default 'linear'
    lr = np.log(r[np.isfinite(r) & (r > 0)])
    mf = float(r[np.isfinite(r)].max()) if np.isfinite(r).any() else 0.0   # a quantile above this touches +inf
    skew = float(((lr - lr.mean()) ** 3).mean() / lr.std() ** 3) if lr.std() > 0 else 0.0
    return dict(ratio=float(x.mean() / y.mean()) if y.mean() > 0 else float('inf'), n=len(insts),
                q0125=q(.0125), q025=q(.025), q05=q(.05), q95=q(.95), q975=q(.975), q9875=q(.9875),
                frac_inf=float(np.mean(np.isinf(r))), frac_undefined=undef, max_finite=mf, skew_log=skew,
                sd_log_x_sqrtN=float(lr.std() * np.sqrt(len(insts))))


def judge_lt(R, line, lo, hi):          # supported if upper bound < line, refuted if lower bound > line
    if R['frac_undefined'] > 0 or not (R[lo] < R['max_finite'] * (1 + 1e-12)) or not (R[hi] < R['max_finite'] * (1 + 1e-12)):
        return 'undetermined'            # plan: 0/0 anywhere, or +inf at a quantile used -> cannot judge
    return 'support' if R[hi] < line else ('refute' if R[lo] > line else 'undetermined')


def med(M, insts, arm, key):
    v = np.array([M[i][arm][key] for i in insts if arm in M[i]], float)
    return dict(median=float(np.median(v)), q1=float(np.quantile(v, .25)), q3=float(np.quantile(v, .75)))


res = {}
for rho in ('0.003', '0.1'):
    M, miss, envbad, Dall = load(rho); I = sorted(M)
    if envbad:
        raise SystemExit(f'DW_ISCALE/DW_EPS differ from eval_cfg: {envbad}')   # plan: stop and investigate
    r = {'N': len(I), 'N_planned': len(SEEDS), 'missing': miss, 'env_mismatch': envbad,
         'G16d_equals_G16': bool(all(all(M[i]['WGd16g'][k] == M[i]['WG16g'][k] for k in ('Rmean', 'switch', 'uniq_obs')) for i in I))}
    pairs = {'Gw/G1024': ('WGw1024g', 'WG1024g'), 'G16/G1024': ('WG16g', 'WG1024g'), 'Gw/Gs': ('WGw1024g', 'WGs1024g'),
             'Gw/Gc': ('WGw1024g', 'WGc1024g'), 'Gs/G1024': ('WGs1024g', 'WG1024g'), 'Gc/G1024': ('WGc1024g', 'WG1024g'),
             'Gl/G1024': ('WGl1024g', 'WG1024g'), 'Ge/G1024': ('WGe1024g', 'WG1024g'), 'T1024/G1024': ('WG1024', 'WG1024g'),
             'T16/G1024': ('WG16', 'WG1024g'), 'G16d/G16': ('WGd16g', 'WG16g')}
    r['ratios'] = {k: ratio_boot(M, I, a, b) for k, (a, b) in pairs.items()}
    if not r['G16d_equals_G16']:
        raise SystemExit('G16d decisions differ from G16')                 # plan: stop and investigate
    R = r['ratios']
    # plan (failures): also every ratio over all seeds that have both of its arms, without dropping on other arms
    r['ratios_pairwise'] = {k: ratio_boot(Dall, sorted(Dall), a, b) for k, (a, b) in pairs.items()}
    if rho == '0.003':
        r['H1'] = judge_lt(R['Gw/G1024'], 0.80, 'q025', 'q975')          # two-sided 95%
        r['H2'] = judge_lt(R['Gw/Gs'], 0.95, 'q0125', 'q9875')           # Bonferroni over H1b, H2: two-sided 97.5%
        r['H2_Gs_better'] = judge_lt(R['Gw/Gs'], 1.0, 'q0125', 'q9875') == 'refute'
        r['desc_Gw_lt_1'] = R['Gw/G1024']['q975'] < 1
        q1 = judge_lt(R['G16/G1024'], 0.80, 'q025', 'q975')
        r['Q1_diff'] = {'support': 'met_0.80_criterion', 'refute': 'not_met', 'undetermined': 'not_confirmed'}[q1]
        if q1 == 'support':
            r['recovered_fraction'] = float(np.log(R['Gw/G1024']['ratio']) / np.log(R['G16/G1024']['ratio']))
    else:
        h = judge_lt(R['Gw/G1024'], 1.0, 'q0125', 'q9875')
        r['H1b'] = {'support': 'refute', 'refute': 'support', 'undetermined': 'undetermined'}[h]   # H1b says ratio > 1
        q = judge_lt(R['G16/G1024'], 1.0, 'q025', 'q975')                 # Q1 at rho 0.1 said G16 > G1024
        r['Q1_direction'] = {'refute': 'direction_confirmed', 'support': 'direction_reversed', 'undetermined': 'not_confirmed'}[q]
    # error correspondence (per instance, median over instances)
    E = {arm: {k: med(M, I, arm, k) for k in ('err_rms', 'err_edge_bias', 'err_edge_bias_h1', 'err_edge_bias_h2', 'err_nbcorr', 'err_ac1', 'err_bias')
               if k in M[I[0]].get(arm, M[I[0]]['WGw1024g'])} for arm in ('WGd16g', 'WGw1024g', 'WGs1024g', 'WGl1024g', 'WGc1024g')}
    r['errors'] = E
    g16, gw, gs = E['WGd16g'], E['WGw1024g'], E['WGs1024g']
    rms_ratio = gw['err_rms']['median'] / g16['err_rms']['median']
    corr = dict(rms_ratio=rms_ratio, rms_ok=0.8 <= rms_ratio <= 1.25,
                nbcorr_diff=gw['err_nbcorr']['median'] - g16['err_nbcorr']['median'])
    corr['nbcorr_ok'] = abs(corr['nbcorr_diff']) <= 0.1
    if 'err_edge_bias' in g16:
        corr['edge_bias_diff'] = gw['err_edge_bias']['median'] - g16['err_edge_bias']['median']
        corr['edge_bias_ok'] = abs(corr['edge_bias_diff']) <= g16['err_rms']['median'] / 4
    pi = lambda arm, k: np.array([M[i][arm][k] for i in I], float)
    corr['frac_inst_rms_ok'] = float(np.mean((lambda z: (z >= 0.8) & (z <= 1.25))(pi('WGw1024g', 'err_rms') / pi('WGd16g', 'err_rms'))))
    corr['frac_inst_nbcorr_ok'] = float(np.mean(np.abs(pi('WGw1024g', 'err_nbcorr') - pi('WGd16g', 'err_nbcorr')) <= 0.1))
    if 'err_edge_bias' in g16:
        corr['frac_inst_edge_bias_ok'] = float(np.mean(np.abs(pi('WGw1024g', 'err_edge_bias') - pi('WGd16g', 'err_edge_bias')) <= pi('WGd16g', 'err_rms') / 4))
    corr['all_three_ok'] = bool(corr['rms_ok'] and corr['nbcorr_ok'] and corr.get('edge_bias_ok', False))
    r['G16_vs_Gw'] = corr
    gs_ratio = gs['err_rms']['median'] / gw['err_rms']['median']
    r['Gs_vs_Gw_rms_ratio'] = gs_ratio; r['Gs_vs_Gw_rms_ok'] = 0.8 <= gs_ratio <= 1.25
    Ic = [i for i in I if 'WGc1024g' in M[i]]; Ie = [i for i in I if 'WGe1024g' in M[i]]
    r['zero_regret_insts'] = {arm: int(sum(M[i][arm]['Rmean'] == 0 for i in I if arm in M[i])) for arm in sorted({a for i in I for a in M[i]})}
    r['diff_rate'] = {arm: float(np.mean([M[i][arm]['diff_rate'] for i in I])) for arm in ('WGw1024g', 'WGs1024g', 'WGl1024g')}
    gwd = float(np.mean([M[i]['WGw1024g']['diff_rate'] for i in Ic])); gcd = float(np.mean([M[i]['WGc1024g']['diff_rate'] for i in Ic]))
    r['Gc_match'] = dict(gw_diff=gwd, gc_diff=gcd, ok=abs(gcd / gwd - 1) <= 0.2 if gwd > 0 else False,
                         clip_frac=float(np.mean([M[i]['WGc1024g']['clip_frac'] for i in Ic])))
    r['Ge'] = dict(eps=float(CFG[rho]['DW_EPS']), diff_rate=float(np.mean([M[i]['WGe1024g']['diff_rate'] for i in Ie])),
                   erand_rate=float(np.mean([M[i]['WGe1024g']['erand_rate'] for i in Ie])))
    arms = sorted({a for i in I for a in M[i]})
    r['describe'] = {arm: {k: float(np.mean([M[i][arm][k] for i in I if arm in M[i]])) for k in ('Rmean', 'switch', 'uniq_obs', 'logloss')}
                     for arm in arms}
    # pooled error statistics over instances (instance means of the per-instance values; plan: descriptive)
    r['errors_pooled'] = {arm: {k: float(np.mean([M[i][arm][k] for i in I if arm in M[i]])) for k in ('err_rms', 'err_edge_bias', 'err_nbcorr', 'err_ac1')
                                if k in M[I[0]].get(arm, {})} for arm in ('WGd16g', 'WGw1024g', 'WGs1024g', 'WGl1024g')}
    res[rho] = r
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps({k: {kk: v[kk] for kk in v if kk in ('N', 'H1', 'H1b', 'H2', 'Q1_diff', 'recovered_fraction')} for k, v in res.items()}, indent=1))
