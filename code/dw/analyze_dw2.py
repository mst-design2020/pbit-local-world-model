"""Stage-2 analysis (plan v5). usage: python analyze_dw2.py DIR [eval]
selection: per-rho tables, FF* choice per policy, SD of d_i with its upper 80% limit, N for 80% power at log 0.95.
eval: D1a (Holm over TS and greedy), D1b, D1', per-rho ratios, controls."""
import json, glob, os, sys, collections
import numpy as np
from scipy import stats
D = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else 'sel'
R = collections.defaultdict(dict)
for f in glob.glob(os.path.join(D, 'base_*.json')) + glob.glob(os.path.join(D, 'pfx_*.json')):
    d = json.load(open(f))
    for m, r in d['methods'].items():
        R[(d['rho'], m)][d['inst']] = r
PRIM = [0.003, 0.01, 0.03, 0.1]
FROZEN = {'TS': 'FF', 'greedy': 'FF'}   # fixed on the selection half (plan v5)
insts = sorted(set(i for v in R.values() for i in v))
def reg(rho, m):
    return np.array([R[(rho, m)][i]['Rmean'] if i in R.get((rho, m), {}) else np.nan for i in insts])
def d_i(a, b, rhos=PRIM):
    return np.nanmean([np.log(reg(r, a) / reg(r, b)) for r in rhos], axis=0)
def tint(x, alpha=0.05):
    x = x[~np.isnan(x)]; n = len(x); m = x.mean(); se = x.std(ddof=1) / np.sqrt(n)
    return m, m - stats.t.ppf(1 - alpha / 2, n - 1) * se, m + stats.t.ppf(1 - alpha / 2, n - 1) * se, x.std(ddof=1), n
out = {}
rhos = sorted(set(k[0] for k in R))
ms = sorted(set(k[1] for k in R))
print('instances', insts)
for pol, suf in (('TS', ''), ('greedy', 'g')):
    print('\n== %s: mean regret by rho' % pol)
    cols = [m for m in ['FF', 'FFmf', 'WG16', 'WG1', 'CG1', 'WGg16', 'WGind16', 'PFX256'] if (m + suf) in ms]
    print('rho     ' + ' '.join('%9s' % c for c in cols))
    for r in rhos:
        print('%-7g ' % r + ' '.join('%9.3f' % np.nanmean(reg(r, c + suf)) if (r, c + suf) in R else '        -' for c in cols))
    ffc = {c: float(np.nanmean([np.log(np.nanmean(reg(r, c + suf))) for r in PRIM])) for c in ('FF', 'FFmf')}
    ffstar = min(ffc, key=ffc.get) if mode == 'sel' else FROZEN[pol]
    print('FF* (selection-frozen in eval):', ffc, '->', ffstar)
    di = d_i('WG16' + suf, ffstar + suf)
    m, lo, hi, sd, n = tint(di)
    sd_up = sd * np.sqrt((n - 1) / stats.chi2.ppf(0.20, n - 1))
    delta = -np.log(0.95)
    Nreq = int(np.ceil(((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) * sd_up / delta) ** 2))
    print('d_i WG16/%s: ratio %.3f [%.3f, %.3f], SD %.3f, SD upper80 %.3f -> N for 80%% power at 0.95: %d'
          % (ffstar, np.exp(m), np.exp(lo), np.exp(hi), sd, sd_up, Nreq))
    for r in rhos:
        if (r, 'WG16' + suf) in R and (r, ffstar + suf) in R:
            x = np.log(reg(r, 'WG16' + suf) / reg(r, ffstar + suf)); mm, l2, h2, _, _ = tint(x)
            print('   rho %-6g WG16/%s %.3f [%.3f, %.3f]' % (r, ffstar, np.exp(mm), np.exp(l2), np.exp(h2)))
    for a, b in (('WGg16', 'WG16'), ('WGind16', 'WG16'), ('WG1', 'CG1'), ('PFX256', 'WG16'), ('PFX256', ffstar)):
        if all((r, a + suf) in R for r in PRIM):
            mm, l2, h2, _, _ = tint(d_i(a + suf, b + suf)); print('   %s/%s over primary rho %.3f [%.3f, %.3f]' % (a, b, np.exp(mm), np.exp(l2), np.exp(h2)))
    out[pol] = dict(ffstar=ffstar, ffc=ffc, ratio=float(np.exp(m)), lo=float(np.exp(lo)), hi=float(np.exp(hi)), sd=float(sd), sd_up=float(sd_up), Nreq=Nreq)
    if pol == 'TS':
        x = d_i('WG16', ffstar) - np.log(reg(0.0, 'WG16') / reg(0.0, ffstar)); mm, l2, h2, _, _ = tint(x)
        print("   D1' (primary minus rho 0, log): %.3f [%.3f, %.3f]" % (mm, l2, h2)); out['D1p'] = [float(mm), float(l2), float(h2)]
print('\nBrier (mean over instances)')
for r in rhos:
    print('%-7g ' % r + ' '.join('%s %.4f' % (m, np.nanmean([v['brier'] for v in R[(r, m)].values()])) for m in ['FF', 'FFmf', 'WG16', 'WG1', 'PFX256'] if (r, m) in R))
json.dump(out, open(os.path.join(D, 'summary_%s.json' % mode), 'w'), indent=1)
