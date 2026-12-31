"""P1d evaluation (plan v1.1 §4, §9) on fresh landscapes 61-84. -> results/phys/p1d_eval.json"""
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'code/phys')
import p1world as pw, p1c
FR = json.load(open('results/phys/p1d_frozen.json'))
WIN = json.load(open('results/phys/p1c_frozen.json'))['W']
lams = (3e-1, 1e-1, 3e-2, 1e-2, 1e-3)
NG = (4, 8, 16, 32, 64); MS = (1, 2, 4, 8, 16); NP = (8, 16, 32, 64, 128, 256, 512, 1024)
REG = {'primary': dict(obs_per_tauw=10, sigma=0.1), 'secondary': dict(obs_per_tauw=3, sigma=0.1)}
NOBS, BURN = 1000, 100

def dg(L, f, gaps=None):
    out = {}
    for l in lams:
        mM = f['CEIL_M'][l][BURN:].mean(); G = f['FLOOR'][l][BURN:].mean() - mM
        for r in L: out[f'{r}_{l}'] = float((L[r][l][BURN:].mean() - mM) / G)
        if gaps is not None:   # plan 10.2: by tercile of the preceding gap
            g = gaps[BURN:]; q1, q2 = np.quantile(g, [1/3, 2/3])
            for t_, sel in (('lo', g <= q1), ('mid', (g > q1) & (g <= q2)), ('hi', g > q2)):
                c = f['CEIL_M'][l][BURN:][sel].mean(); Gt = f['FLOOR'][l][BURN:][sel].mean() - c
                for r in L:
                    if r.startswith('R6'): out[f'{r}_{l}_{t_}'] = float((L[r][l][BURN:][sel].mean() - c) / Gt)
    return out

def one(job):
    ls, reg, kind, N, k = job
    P = dict(pw.DEFAULTS); P['regimes'] = {'r': REG[reg]}
    W = pw.World(ls, P); S = W.simulate(NOBS, 'r', np.random.default_rng(1000 + ls))
    f = pw.run_filters(W, S, lams); to = S['tau_obs']
    L = p1c.run_C(W, S, N, k, 1.0, 3 * to, WIN * to, lams, 5000 + ls, 'C2', extra=(kind == 'probe'), ms=MS)
    return dict(ls=ls, reg=reg, kind=kind, N=N, kappa=k, **dg(L, f, S['dts'] if kind == 'probe' else None))

if __name__ == '__main__':
    jobs = []
    for ls in range(61, 85):
        jobs += [(ls, 'primary', 'probe', N, 1.0) for N in NG]
        jobs += [(ls, 'primary', 'members', N, 1.0) for N in NP]
        jobs += [(ls, 'secondary', 'probe', 64, 1.0)]
        jobs += [(ls, 'primary', 'probe', 64, k) for k in (0.5, 2.0)]
    jobs.sort(key=lambda j: -j[3])   # big first
    with Pool(4) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    json.dump(rows, open('results/phys/p1d_eval.json', 'w'), indent=0)
    print('done', len(rows))
