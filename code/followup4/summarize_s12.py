# Summarize s12: per size and room, for each stopping rule: mean cost, median/max stop tick, nonstop fraction,
# early-loss fraction (stopped with exact success < vi - tol), mean loss, mean wait after reach (t - t_reach).
import json, glob, sys, os, numpy as np
from collections import defaultdict
d = sys.argv[1] if len(sys.argv) > 1 else '../../results/followup4/s12_compare'
P = defaultdict(dict); tol = 0.01
for f in sorted(glob.glob(os.path.join(d, 'n*_r*_q*.json'))):
    o = json.load(open(f)); tol = o['cfg']['tol']
    for p in o['problems']: P[(o['size'], o['room'])][p['q']] = p
for f in sorted(glob.glob(os.path.join(d, 'n*_r*', 'q*.json'))):
    n, r = os.path.basename(os.path.dirname(f))[1:].split('_r'); p = json.load(open(f)); P[(int(n), int(r))][p['q']] = p
P = {k: [(p, tol) for _, p in sorted(v.items())] for k, v in P.items()}
rules = None; rows = []
for (n, r), ps in sorted(P.items()):
    if rules is None: rules = list(ps[0][0]['rules'].keys())
    for nm in rules:
        cost = [p['rules'][nm]['cost'] for p, _ in ps]; t = [p['rules'][nm]['t'] for p, _ in ps]
        loss = [max(p['vi'] - p['rules'][nm]['succ'], 0) for p, _ in ps]
        early = [p['rules'][nm]['succ'] < p['vi'] - tol for p, tol in ps]
        wait = [p['rules'][nm]['t'] - p['t_reach'] for p, _ in ps if p['t_reach'] is not None and p['rules'][nm]['succ'] >= p['vi'] - tol]
        rows.append(dict(n=n, room=r, rule=nm, nq=len(ps), cost=float(np.mean(cost)), med=float(np.median(t)), mx=int(max(t)),
                         nonstop=float(np.mean([p['rules'][nm]['nonstop'] for p, _ in ps])), early=float(np.mean(early)), loss=float(np.mean(loss)),
                         wait=float(np.median(wait)) if wait else None, succ=float(np.mean([p['rules'][nm]['succ'] for p, _ in ps])), vi=float(np.mean([p['vi'] for p, _ in ps]))))
    reach = [p['t_reach'] for p, _ in ps]
    print(f'# n{n} room{r}: {len(ps)} problems, t_reach median {np.median([x for x in reach if x is not None]) if any(x is not None for x in reach) else None}, never reached {sum(x is None for x in reach)}')
json.dump(rows, open(os.path.join(d, 'summary_rows.json'), 'w'), indent=0)
# pooled per size
for n in sorted({x['n'] for x in rows}):
    print(f'\n== {n}x{n} (rooms pooled) ==  rule: cost  median  max  nonstop  early-loss  mean-loss  wait-after-reach(median)')
    for nm in rules:
        rr = [x for x in rows if x['n'] == n and x['rule'] == nm]; w = sum(x['nq'] for x in rr)
        f = lambda k: sum(x[k] * x['nq'] for x in rr) / w
        ws = [x['wait'] for x in rr if x['wait'] is not None]
        print(f"{nm:14s} {f('cost'):7.0f} {np.median([x['med'] for x in rr]):6.0f} {max(x['mx'] for x in rr):5d} {f('nonstop'):6.2f} {f('early'):6.3f} {f('loss'):7.4f} {np.median(ws) if ws else float('nan'):6.0f}")
