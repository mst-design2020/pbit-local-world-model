"""Recompute one stored job per shard file (and the first primary job, run before BLAS threads were set to 1)
and compare with the stored result. Not part of the analysis; a check that the shards are the same computation."""
import json, glob, sys, os
sys.path.insert(0, os.path.dirname(__file__))
import h1
from h1_eval import job, GRID
import numpy as np


def cmp(a, b, path=''):
    if isinstance(a, dict):
        return max([cmp(a[k], b[k], path + '/' + k) for k in a] + [0.0])
    if isinstance(a, list):
        return max([cmp(x, y, path) for x, y in zip(a, b)] + [0.0])
    if isinstance(a, (int, float)):
        return abs(float(a) - float(b)) / max(1.0, abs(float(a)))
    return 0.0 if a == b else float('inf')


if __name__ == '__main__':
    files = ['results/phys/h1_eval_runs.json'] + sorted(glob.glob('results/phys/h1_eval_runs_shard*.json'))
    picks = []
    for f in files:
        R = json.load(open(f))
        picks.append((f, R[0]))
        if f.endswith('runs.json'):
            picks.append((f, R[-1]))
    out = []
    for f, d in picks:
        beta = h1.BETA_C if abs(d['beta'] - h1.BETA_C) < 1e-9 else d['beta']
        r = json.loads(json.dumps(job((d['L'], beta, (d['m_obs'], d['q'], d['r_obs']), d['seed'])), default=float))
        e = cmp(d, r)
        out.append(dict(file=f, key=[d['L'], d['beta'], d['m_obs'], d['q'], d['r_obs'], d['seed']], max_rel_diff=e))
        print(out[-1], flush=True)
    json.dump(out, open('results/phys/h1_verify_shards.json', 'w'), indent=1)
