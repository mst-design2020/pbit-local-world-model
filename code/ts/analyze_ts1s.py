"""TS1s screen: ratio sum R_EX / sum R_IND at T (cluster bootstrap over instances), plus descriptive ratios."""
import json, glob, sys, os, collections
import numpy as np
D = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
rng = np.random.default_rng(0)
data = collections.defaultdict(dict)   # cond -> inst -> {m: array reps x curve}
for f in sorted(glob.glob(os.path.join(D, 'n8_*_main.json'))):
    b = os.path.basename(f).split('_'); cond = '_'.join(b[1:3]); inst = b[3]
    d = json.load(open(f)); reps = list(d['reps'].values())
    data[cond][inst] = {m: np.array([r[m]['curve'] for r in reps]) for m in ('EX', 'IND', 'GR')}
out = {}
for cond, insts in sorted(data.items()):
    I = sorted(insts)
    def ratio(idx, j, m='EX', base='IND', lo=None):
        num = sum(insts[I[i]][m][:, j].sum() - (insts[I[i]][m][:, lo].sum() if lo is not None else 0) for i in idx)
        den = sum(insts[I[i]][base][:, j].sum() - (insts[I[i]][base][:, lo].sum() if lo is not None else 0) for i in idx)
        return num / den
    full = np.arange(len(I)); last = insts[I[0]]['EX'].shape[1] - 1
    r = ratio(full, last); bs = [ratio(rng.integers(0, len(I), len(I)), last) for _ in range(B)]
    ci = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    out[cond] = dict(n_inst=len(I), ratio_T=float(r), ci=ci, found=bool(r <= 0.8 and ci[1] < 1),
                     ratio_100=float(ratio(full, 9)), ratio_300=float(ratio(full, 29)),
                     late_perday_ratio=float(ratio(full, last, lo=69)),
                     EX_over_GR=float(ratio(full, last, base='GR')),
                     R_EX=float(np.mean([insts[i]['EX'][:, last].mean() for i in I])),
                     R_IND=float(np.mean([insts[i]['IND'][:, last].mean() for i in I])),
                     R_GR=float(np.mean([insts[i]['GR'][:, last].mean() for i in I])))
    print(cond, json.dumps(out[cond]))
json.dump(out, open(os.path.join(D, 'analysis_screen.json'), 'w'), indent=1)
