"""P1b stage A, step 1 (plan v2.1 §8.3, §9.1): choose readout (R1/R2), W, lambda, delta for A1'
at kappa=1, N=64 on landscapes 1-6, primary regime. Lowest median Delta/G. Writes frozen choice."""
import sys, json, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'code/phys')
import p1world as pw, p1b
lams = (1e-2, 1e-3, 1e-4)
Wf = (1/8, 1/4, 1/2, 1.0); Df = (0.03, 0.1, 0.3, 0.6)
P = dict(pw.DEFAULTS); P['regimes'] = {'r': dict(obs_per_tauw=10, sigma=0.1)}
NOBS, BURN = 1000, 100

def one(args):
    ls, wf, df = args
    W = pw.World(ls, P); S = W.simulate(NOBS, 'r', np.random.default_rng(1000 + ls))
    f = pw.run_filters(W, S, lams); res = {}
    L = p1b.run_A1p(W, S, 64, 1.0, 1.0, df * S['tau_obs'], wf * S['tau_obs'], lams, 5000 + ls)
    for l in lams:
        mM = f['CEIL_M'][l][BURN:].mean(); G = f['FLOOR'][l][BURN:].mean() - mM
        for r in L: res[f'{r}_{l}'] = (L[r][l][BURN:].mean() - mM) / G
    return dict(ls=ls, W=wf, delta=df, **res)

if __name__ == '__main__':
    with Pool(4) as pool:
        rows = pool.map(one, list(itertools.product(range(1, 7), Wf, Df)))
    json.dump(rows, open('results/phys/p1b_select.json', 'w'), indent=0)
    best = None
    for wf, df in itertools.product(Wf, Df):
        sel = [r for r in rows if r['W'] == wf and r['delta'] == df]
        for rd in ('R1', 'R2'):
            for l in lams:
                m = float(np.median([r[f'{rd}_{l}'] for r in sel]))
                if best is None or m < best['median']:
                    best = dict(readout=rd, W=wf, lam=l, delta=df, median=m)
        print(f"W={wf:5} d={df:4} " + ' '.join(
            f"{rd}_{l}={np.median([r[f'{rd}_{l}'] for r in sel]):.3f}" for rd in ('R1', 'R2', 'R3') for l in (1e-3,)), flush=True)
    print('FROZEN', best)
    json.dump(best, open('results/phys/p1b_frozen.json', 'w'), indent=1)
