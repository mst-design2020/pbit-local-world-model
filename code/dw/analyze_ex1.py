"""EX1 (plan v5) analysis, run once on the evaluation set. Writes every interval and judgement of the plan.

usage: python analyze_ex1.py EVAL_DIR OUT_JSON
"""
import glob, json, os, sys
import numpy as np

ev, out = sys.argv[1], sys.argv[2]
B, SEED = 20000, 20261228


def load(rho):
    D = {}
    for kind in ('main', 'gc', 'ge'):
        for f in glob.glob(os.path.join(ev, f'{kind}_r{rho}_i*.json')):
            J = json.load(open(f)); D.setdefault(J['inst'], {}).update(J['methods'])
    need = ['WG16g', 'WGd16g', 'WG1024g', 'WGw1024g', 'WGl1024g', 'WGs1024g', 'WG16', 'WG1024', 'WGc1024g', 'WGe1024g']
    full = {i: m for i, m in D.items() if all(a in m for a in need)}
    return full, sorted(set(D) - set(full))


def ratio_boot(M, insts, a, b):
    x = np.array([M[i][a]['Rmean'] for i in insts]); y = np.array([M[i][b]['Rmean'] for i in insts])
    rs = np.random.RandomState(SEED); ix = rs.randint(len(insts), size=(B, len(insts)))
    r = x[ix].mean(1) / y[ix].mean(1)
    q = lambda p: float(np.quantile(r, p))     # numpy default 'linear'
    return dict(ratio=float(x.mean() / y.mean()), q025=q(.025), q05=q(.05), q95=q(.95), q975=q(.975),
                sd_log_x_sqrtN=float(np.log(r).std() * np.sqrt(len(insts))))


def judge_lt(R, line, lo, hi):          # supported if upper bound < line, refuted if lower bound > line
    return 'support' if R[hi] < line else ('refute' if R[lo] > line else 'undetermined')


def med(M, insts, arm, key):
    v = np.array([M[i][arm][key] for i in insts], float)
    return dict(median=float(np.median(v)), q1=float(np.quantile(v, .25)), q3=float(np.quantile(v, .75)))


res = {}
for rho in ('0.003', '0.1'):
    M, dropped = load(rho); I = sorted(M)
    r = {'N': len(I), 'dropped_insts': dropped}
    pairs = {'Gw/G1024': ('WGw1024g', 'WG1024g'), 'G16/G1024': ('WG16g', 'WG1024g'), 'Gw/Gs': ('WGw1024g', 'WGs1024g'),
             'Gw/Gc': ('WGw1024g', 'WGc1024g'), 'Gs/G1024': ('WGs1024g', 'WG1024g'), 'Gc/G1024': ('WGc1024g', 'WG1024g'),
             'Gl/G1024': ('WGl1024g', 'WG1024g'), 'Ge/G1024': ('WGe1024g', 'WG1024g'), 'T1024/G1024': ('WG1024', 'WG1024g'),
             'T16/G1024': ('WG16', 'WG1024g'), 'G16d/G16': ('WGd16g', 'WG16g')}
    r['ratios'] = {k: ratio_boot(M, I, a, b) for k, (a, b) in pairs.items()}
    R = r['ratios']
    if rho == '0.003':
        r['H1'] = judge_lt(R['Gw/G1024'], 0.80, 'q05', 'q95')
        r['H2'] = judge_lt(R['Gw/Gs'], 0.95, 'q025', 'q975')
        r['desc_Gw_lt_1'] = R['Gw/G1024']['q95'] < 1
        q1 = judge_lt(R['G16/G1024'], 0.80, 'q05', 'q95')
        r['Q1_diff'] = {'support': 'reproduced', 'refute': 'not_reproduced', 'undetermined': 'not_confirmed'}[q1]
        if q1 == 'support':
            r['recovered_fraction'] = float(np.log(R['Gw/G1024']['ratio']) / np.log(R['G16/G1024']['ratio']))
    else:
        h = judge_lt(R['Gw/G1024'], 1.0, 'q025', 'q975')
        r['H1b'] = {'support': 'refute', 'refute': 'support', 'undetermined': 'undetermined'}[h]   # H1b says ratio > 1
        r['Q1_direction_G16_gt_G1024'] = R['G16/G1024']['q05'] > 1
    # error correspondence (per instance, median over instances)
    E = {arm: {k: med(M, I, arm, k) for k in ('err_rms', 'err_edge_bias', 'err_nbcorr', 'err_ac1', 'err_bias')
               if k in M[I[0]][arm]} for arm in ('WGd16g', 'WGw1024g', 'WGs1024g', 'WGl1024g', 'WGc1024g')}
    r['errors'] = E
    g16, gw, gs = E['WGd16g'], E['WGw1024g'], E['WGs1024g']
    rms_ratio = gw['err_rms']['median'] / g16['err_rms']['median']
    corr = dict(rms_ratio=rms_ratio, rms_ok=0.8 <= rms_ratio <= 1.25,
                nbcorr_diff=gw['err_nbcorr']['median'] - g16['err_nbcorr']['median'])
    corr['nbcorr_ok'] = abs(corr['nbcorr_diff']) <= 0.1
    if 'err_edge_bias' in g16:
        corr['edge_bias_diff'] = gw['err_edge_bias']['median'] - g16['err_edge_bias']['median']
        corr['edge_bias_ok'] = abs(corr['edge_bias_diff']) <= g16['err_rms']['median'] / 4
    r['G16_vs_Gw'] = corr
    gs_ratio = gs['err_rms']['median'] / gw['err_rms']['median']
    r['Gs_vs_Gw_rms_ratio'] = gs_ratio; r['Gs_vs_Gw_rms_ok'] = 0.8 <= gs_ratio <= 1.25
    gwd = float(np.mean([M[i]['WGw1024g']['diff_rate'] for i in I])); gcd = float(np.mean([M[i]['WGc1024g']['diff_rate'] for i in I]))
    r['Gc_match'] = dict(gw_diff=gwd, gc_diff=gcd, ok=abs(gcd / gwd - 1) <= 0.2 if gwd > 0 else False,
                         clip_frac=float(np.mean([M[i]['WGc1024g']['clip_frac'] for i in I])))
    r['Ge'] = dict(diff_rate=float(np.mean([M[i]['WGe1024g']['diff_rate'] for i in I])),
                   erand_rate=float(np.mean([M[i]['WGe1024g']['erand_rate'] for i in I])))
    r['describe'] = {arm: {k: float(np.mean([M[i][arm][k] for i in I])) for k in ('Rmean', 'switch', 'uniq_obs', 'logloss')}
                     for arm in M[I[0]]}
    res[rho] = r
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps({k: {kk: v[kk] for kk in v if kk in ('N', 'H1', 'H1b', 'H2', 'Q1_diff', 'recovered_fraction')} for k, v in res.items()}, indent=1))
