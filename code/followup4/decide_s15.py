# Apply the criteria fixed in PLAN_部屋7-9_答え合わせ.md to the held-out run (rooms 7-9).
import json, glob, os, sys, numpy as np
from collections import defaultdict
d = sys.argv[1] if len(sys.argv) > 1 else '../../results/followup4/s15_heldout'; P = defaultdict(list)
for f in glob.glob(os.path.join(d, 'n*_r*', 'q*.json')):
    n = int(os.path.basename(os.path.dirname(f))[1:].split('_r')[0]); P[n].append(json.load(open(f)))
for n in sorted(P):
    ps = P[n]; print(f'== {n}x{n}: {len(ps)} problems')
    for dl in (0.1, 0.05):
        k = f'target2_{dl}'; st = [p['rules'][k] for p in ps if not p['rules'][k]['nonstop']]
        a = np.mean([v['relerr90'] <= dl for v in st]) if st else float('nan'); b = len(st) / len(ps)
        cost = np.mean([p['rules'][k]['cost'] for p in ps]); loss = np.mean([max(p['vi'] - p['rules'][k]['succ'], 0) for p in ps]) * 100
        early = np.mean([p['rules'][k]['succ'] < p['vi'] - 0.01 for p in ps])
        line = f'  delta={dl}: A share p90<=delta {a:.2f} ({"OK" if a >= 0.9 else "NOT MET"})'
        line += f' | stopped {b:.2f}' + (f' (B {"OK" if b >= 0.95 else "NOT MET"})' if dl == 0.1 else ' (report only)')
        line += f' | relerr median {np.median([v["relerr"] for v in st]):.3f} | cost {cost:.0f} | early {early:.2f} | loss {loss:.2f}pt'
        print(line)
    for k in ('local_0.3', 'value_0.3', 'ours', 'fixed_1024', 'fixed_2048'):
        ns = np.mean([p['rules'][k]['nonstop'] for p in ps]); loss = np.mean([max(p['vi'] - p['rules'][k]['succ'], 0) for p in ps]) * 100
        cost = np.mean([p['rules'][k]['cost'] for p in ps]); early = np.mean([p['rules'][k]['succ'] < p['vi'] - 0.01 for p in ps])
        extra = f' (C {"OK" if ns <= 0.02 and loss <= 0.5 else "NOT MET"})' if k == 'local_0.3' else ''
        print(f'  {k:11s} cost {cost:5.0f} nonstop {ns:.2f} early {early:.2f} loss {loss:.2f}pt{extra}')
