"""Merge sharded H1 evaluation outputs into results/phys/h1_eval_runs.json before the single analysis run.
Stops on duplicates, on a job outside the planned list, or on a missing job."""
import json, glob, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import h1
from h1_eval import SEEDS, GRID, SEL
p = SEL['primary']; prim = (p['m_obs'], p['q'], p['r_obs'])
order = [prim] + [g for g in GRID if g != prim]
jobs = [(4, h1.BETA_C, g, s) for g in order for s in SEEDS]
jobs += [(4, 0.3, prim, s) for s in SEEDS] + [(3, h1.BETA_C, g, s) for g in order for s in SEEDS]
want = {(j[0], round(j[1], 6), *j[2], j[3]) for j in jobs}
key = lambda d: (d['L'], round(d['beta'], 6), d['m_obs'], d['q'], d['r_obs'], d['seed'])
from h1_verify_shards import cmp
allr, seen, overlap = [], {}, 0
for f in ['results/phys/h1_eval_runs.json'] + sorted(glob.glob('results/phys/h1_eval_runs_shard*.json')):
    for d in json.load(open(f)):
        k = key(d)
        if k in seen:   # same job run on two machines (reverse pass): must agree
            assert cmp(seen[k], d) < 1e-9, f'overlapping job disagrees: {k}'; overlap += 1; continue
        seen[k] = d; allr.append(d)
print('overlapping jobs (agree):', overlap)
ks = [key(d) for d in allr]
assert set(ks) <= want, 'job outside the planned list'
missing = want - set(ks)
assert not missing, f'{len(missing)} jobs missing'
json.dump(allr, open('results/phys/h1_eval_runs.json', 'w'))
print('merged', len(allr), 'of', len(want))
