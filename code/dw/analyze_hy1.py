"""HY1 analysis: ratio of instance-mean regrets, geometric mean over rho sets, paired bootstrap."""
import json, glob, os, sys, collections
import numpy as np
D = sys.argv[1]
R = collections.defaultdict(dict); B = collections.defaultdict(dict); OPS = collections.defaultdict(list)
for f in glob.glob(os.path.join(D, 'base_*.json')):
    d = json.load(open(f))
    for m, r in d['methods'].items():
        R[(d['rho'], m)][d['inst']] = r['Rmean']; B[(d['rho'], m)][d['inst']] = r['brier']; OPS[m].append(sum(r['ops']))
insts = sorted(set(i for v in R.values() for i in v)); n = len(insts)
rhos = sorted(set(k[0] for k in R)); PRIM = [0.003, 0.01, 0.03, 0.1]; FAST = [0.03, 0.1]; SLOW = [0.003, 0.01]
idx = np.random.RandomState(0).randint(0, n, (20000, n))
def M(r, m): return np.array([R[(r, m)][i] for i in insts])
def cmp(a, b, rs):
    A = np.array([M(r, a) for r in rs]); Bm = np.array([M(r, b) for r in rs])
    est = np.exp(np.mean(np.log(A.mean(1) / Bm.mean(1))))
    bs = np.exp(np.mean(np.log(A[:, idx].mean(2) / Bm[:, idx].mean(2)), axis=0))
    lo, hi = np.percentile(bs, [2.5, 97.5]); return est, lo, hi, float(np.mean(bs >= 1))
out = {}
print('n instances', n)
for pol, suf in (('TS', ''), ('greedy', 'g')):
    ms = [m for m in ['FF', 'FFmf', 'FFcal', 'FFmfcal', 'WG16', 'WGg16', 'WGm32', 'WGm464', 'HY16', 'HYmf16', 'HYind16', 'HYmfind16'] if (0.1, m + suf) in R]
    print('\n== %s mean regret' % pol); print('rho    ' + ' '.join('%9s' % m for m in ms))
    for r in rhos: print('%-6g ' % r + ' '.join('%9.3f' % M(r, m + suf).mean() for m in ms))
    print('Brier'); 
    for r in rhos: print('%-6g ' % r + ' '.join('%9.4f' % np.mean(list(B[(r, m + suf)].values())) for m in ms))
    for a, b, rs, lab in [('HY16', 'FF', PRIM, 'H1'), ('HY16', 'FFcal', PRIM, 'H1cal'), ('HYmf16', 'FF', PRIM, 'H1mf'),
                          ('HY16', 'WG16', FAST, 'H2a'), ('HY16', 'WGg16', FAST, 'H2b'), ('HY16', 'WG16', SLOW, 'H3'),
                          ('HY16', 'WGm464', PRIM, 'H4'), ('HYmf16', 'WGm32', PRIM, 'H4mf'), ('HYmf16', 'WG16', FAST, 'mf-fast'),
                          ('WG16', 'FF', PRIM, 'WG/FF'), ('WG16', 'FFcal', PRIM, 'WG/FFcal'), ('HYind16', 'HY16', PRIM, 'ind')]:
        if (0.1, a + suf) not in R or (0.1, b + suf) not in R: continue
        est, lo, hi, p = cmp(a + suf, b + suf, rs)
        per = ' '.join('%g:%.2f' % (r, M(r, a + suf).mean() / M(r, b + suf).mean()) for r in rhos)
        print('%-8s %-16s %.3f [%.3f, %.3f] p %.3f | %s' % (lab, a + '/' + b, est, lo, hi, p, per))
        out['%s %s' % (pol, lab)] = dict(ratio=est, lo=lo, hi=hi, p=p)
print('\nmean counted ops (TS):', {m: '%.3g' % np.mean(v) for m, v in OPS.items() if not m.endswith('g')})
json.dump(out, open(os.path.join(D, 'summary_hy1.json'), 'w'), indent=1)
