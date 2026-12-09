# For the accuracy-target rule: among problems where it stopped, how often is the 90th-percentile relative value error <= delta?
import json, glob, os, sys, numpy as np
from collections import defaultdict
d = sys.argv[1]; R = defaultdict(list)
for f in glob.glob(os.path.join(d, 'n*_r*', 'q*.json')):
    n = int(os.path.basename(os.path.dirname(f))[1:].split('_r')[0]); p = json.load(open(f))
    for k, v in p['rules'].items():
        if k.startswith('target2_'): R[(n, k)].append((v, p['vi']))
for (n, k), xs in sorted(R.items()):
    dl = float(k.split('_')[1]); st = [v for v, _ in xs if not v['nonstop']]
    ok = [v['relerr90'] <= dl for v in st]
    print(f"{n}x{n} {k:12s} n={len(xs)} stopped {len(st)/len(xs):.2f} | relerr median {np.median([v['relerr'] for v in st]) if st else float('nan'):.3f} "
          f"p90-of-places median {np.median([v['relerr90'] for v in st]) if st else float('nan'):.3f} | share with p90 <= delta {np.mean(ok) if ok else float('nan'):.2f} "
          f"| cost mean {np.mean([v['cost'] for v, _ in xs]):.0f} | loss mean {np.mean([max(vi - v['succ'], 0) for v, vi in xs])*100:.2f}pt")
