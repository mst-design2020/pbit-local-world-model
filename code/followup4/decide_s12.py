# Apply the pre-fixed criteria of PLAN_S12 to summary_rows.json (run summarize_s12.py first).
import json, sys, os, numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else '../../results/followup4/s12_compare'
rows = json.load(open(os.path.join(d, 'summary_rows.json')))
get = lambda n, r, nm: next(x for x in rows if x['n'] == n and x['room'] == r and x['rule'] == nm)
sizes = sorted({x['n'] for x in rows}); rooms = sorted({x['room'] for x in rows})
budgets = sorted({int(x['rule'].split('_')[1]) for x in rows if x['rule'].startswith('fixed_')})
print('Main 1: success of ours vs fixed-count curve at the same mean cost (linear interpolation)')
win = 0; tot = 0
for n in sizes:
    for r in rooms:
        try: o = get(n, r, 'ours')
        except StopIteration: continue
        xs = [get(n, r, f'fixed_{b}')['cost'] for b in budgets]; ys = [get(n, r, f'fixed_{b}')['succ'] for b in budgets]
        fy = float(np.interp(o['cost'], xs, ys)); ok = o['succ'] >= fy; win += ok; tot += 1
        print(f'  {n}x{n} room{r}: ours cost {o["cost"]:.0f} succ {o["succ"]:.4f} | fixed at same cost {fy:.4f} | {"ours >= fixed" if ok else "fixed higher"} ({(o["succ"]-fy)*100:+.2f} pt)')
print(f'  -> {win}/{tot} rooms (criterion: >= 7 of 9 per plan; here {len(sizes)}x{len(rooms)} size-room pairs)')

print('\nMain 2: tune each family at 16x16 (cheapest knob whose mean loss <= ours at 16), carry it to 24 and 32')
rin = lambda n: [r for r in rooms if any(x['n'] == n and x['room'] == r for x in rows)]
pool = lambda n, nm, k: np.average([get(n, r, nm)[k] for r in rin(n)], weights=[get(n, r, nm)['nq'] for r in rin(n)])
fams = {'fixed': [f'fixed_{b}' for b in budgets], 'patience': [x for x in sorted({x['rule'] for x in rows}) if x.startswith('patience_')],
        'collapse': [x for x in sorted({x['rule'] for x in rows}) if x.startswith('collapse_')], 'value': [x for x in sorted({x['rule'] for x in rows}) if x.startswith('value_')],
        'rhat': [x for x in sorted({x['rule'] for x in rows}) if x.startswith('rhat_')]}
o16 = pool(sizes[0], 'ours', 'loss')
for fam, names in fams.items():
    ok = [nm for nm in names if pool(sizes[0], nm, 'loss') <= o16]
    if not ok: print(f'  {fam}: no knob reaches ours\' loss at {sizes[0]}'); continue
    nm = min(ok, key=lambda x: pool(sizes[0], x, 'cost'))
    line = f'  {fam:9s} -> {nm:12s}'
    for n in sizes:
        line += f' | {n}: cost {pool(n, nm, "cost"):5.0f} loss {pool(n, nm, "loss")*100:5.2f}pt early {pool(n, nm, "early"):.2f} nonstop {pool(n, nm, "nonstop"):.2f}'
    print(line)
line = '  ours                     '
for n in sizes: line += f' | {n}: cost {pool(n, "ours", "cost"):5.0f} loss {pool(n, "ours", "loss")*100:5.2f}pt early {pool(n, "ours", "early"):.2f} nonstop {pool(n, "ours", "nonstop"):.2f}'
print(line)
print('  (plan criterion: a carried knob loses >= 3 pt of success vs ours at 24 or 32)')
