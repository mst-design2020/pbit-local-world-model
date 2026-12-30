"""PLAN H1 v2.4 section 5: development grid on world seeds 1-6 (exact, prior, mean-field, block filters).
Usage: python3 code/phys/h1_dev.py  -> results/phys/h1_dev_runs.json (one entry per combination x seed)."""
import sys, os, json, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__)); import h1

L, T = 4, 2000.0
GRID = list(itertools.product([2, 4], [0.05, 0.1, 0.2], [0.5, 1.0, 2.0]))
SEEDS = range(1, 7)
OUT = 'results/phys/h1_dev_runs.json'


def job(arg):
    (m, q, r), seed = arg
    W = h1.simulate_world(L, m, q, r, h1.BETA_C, T, seed)
    E = h1.run_exact(W); M = h1.run_meanfield_fast(W); B = h1.run_block_fast(W)   # numba version, equal to rounding
    return dict(m_obs=m, q=q, r_obs=r, seed=seed, nobs=len(W['t']),
                exact_s=E['exact_s'].sum(), exact_h=E['exact_h'].sum(), prior_s=E['prior_s'].sum(), prior_h=E['prior_h'].sum(),
                mf_s=M['s'].sum(), mf_h=M['h'].sum(), block_s=B['s'].sum(), block_h=B['h'].sum())


if __name__ == '__main__':
    done = json.load(open(OUT)) if os.path.exists(OUT) else []
    key = lambda d: (d['m_obs'], d['q'], d['r_obs'], d['seed'])
    have = {key(d) for d in done}
    todo = [(g, s) for g in GRID for s in SEEDS if (*g, s) not in have]
    with Pool(4) as p:
        for res in p.imap_unordered(job, todo):
            done.append(res); json.dump(done, open(OUT, 'w'), indent=0)
            print(len(done), key(res), flush=True)
