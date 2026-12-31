"""P1c selection (plan v1.1 §4, §9.1): readout (R1/R2), W, lambda for C2 at kappa=1, N=64,
L=tau_obs (fast pulse), landscapes 7-12, primary regime. Writes results/phys/p1c_frozen.json."""
import sys, json, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'code/phys')
import p1world as pw, p1c
lams = (1e-2, 1e-3, 1e-4); Wf = (1/8, 1/4, 1/2, 1.0)
P = dict(pw.DEFAULTS); P['regimes'] = {'r': dict(obs_per_tauw=10, sigma=0.1)}
NOBS, BURN = 1000, 100

def one(args):
    ls, wf = args
    W = pw.World(ls, P); S = W.simulate(NOBS, 'r', np.random.default_rng(1000 + ls))
    f = pw.run_filters(W, S, lams); res = {}
    L = p1c.run_C(W, S, 64, 1.0, 1.0, S['tau_obs'], wf * S['tau_obs'], lams, 5000 + ls, 'C2')
    for l in lams:
        mM = f['CEIL_M'][l][BURN:].mean(); G = f['FLOOR'][l][BURN:].mean() - mM
        for r in L: res[f'{r}_{l}'] = (L[r][l][BURN:].mean() - mM) / G
    return dict(ls=ls, W=wf, **res)

if __name__ == '__main__':
    with Pool(4) as pool:
        rows = pool.map(one, list(itertools.product(range(7, 13), Wf)))
    json.dump(rows, open('results/phys/p1c_select.json', 'w'), indent=0)
    best = None
    for wf in Wf:
        sel = [r for r in rows if r['W'] == wf]
        for rd in ('R1', 'R2'):
            for l in lams:
                m = float(np.median([r[f'{rd}_{l}'] for r in sel]))
                if best is None or m < best['median']:
                    best = dict(readout=rd, W=wf, lam=l, median=m)
        print(f"W={wf:5} " + ' '.join(f"{rd}_{l}={np.median([r[f'{rd}_{l}'] for r in sel]):.3f}"
                                     for rd in ('R1', 'R2', 'R3') for l in lams), flush=True)
    print('FROZEN', best)
    json.dump(best, open('results/phys/p1c_frozen.json', 'w'), indent=1)
