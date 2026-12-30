"""Ratio-of-means form (plan v4 D1a wording): geometric mean over the primary rho of
mean_i R_i(A) / mean_i R_i(B), paired bootstrap over instances. Used for greedy, where some
per-instance regrets are exactly 0 and the per-instance log ratio of plan v5 is undefined."""
import json, glob, os, sys, collections
import numpy as np
D = sys.argv[1]
R = collections.defaultdict(dict)
for f in glob.glob(os.path.join(D, 'base_*.json')) + glob.glob(os.path.join(D, 'pfx_*.json')):
    d = json.load(open(f))
    for m, r in d['methods'].items():
        R[(d['rho'], m)][d['inst']] = r['Rmean']
insts = sorted(set(i for v in R.values() for i in v)); n = len(insts)
PRIM = [0.003, 0.01, 0.03, 0.1]
def M(r, m): return np.array([R[(r, m)][i] for i in insts])
rs = np.random.RandomState(0); B = 20000
idx = rs.randint(0, n, (B, n))
res = {}
for pol, suf in (('TS', ''), ('greedy', 'g')):
    for a, b in (('WG16', 'FF'), ('WG16', 'FFmf'), ('WGg16', 'WG16'), ('WG1', 'CG1'), ('WGind16', 'WG16')):
        if pol == 'greedy' and a == 'WGind16':
            continue
        A = np.array([M(r, a + suf) for r in PRIM]); Bm = np.array([M(r, b + suf) for r in PRIM])
        est = np.exp(np.mean(np.log(A.mean(1) / Bm.mean(1))))
        bs = np.exp(np.mean(np.log(A[:, idx].mean(2) / Bm[:, idx].mean(2)), axis=0))
        lo, hi = np.percentile(bs, [2.5, 97.5]); p1 = float(np.mean(bs >= 1.0))  # one-sided p for ratio<1
        per = {r: float(M(r, a + suf).mean() / M(r, b + suf).mean()) for r in [0.0] + PRIM + [0.3]}
        res['%s %s/%s' % (pol, a, b)] = dict(ratio=float(est), lo=float(lo), hi=float(hi), p_lt1=p1, per_rho=per)
        print('%-7s %-14s %.3f [%.3f, %.3f] p(ratio<1 fails)=%.3f  per rho: %s' % (pol, a + '/' + b, est, lo, hi, p1,
              ' '.join('%g:%.2f' % (k, v) for k, v in per.items())))
json.dump(res, open(os.path.join(D, 'summary_eval_ratio_of_means.json'), 'w'), indent=1)
