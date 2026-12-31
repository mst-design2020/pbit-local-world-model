"""P1d selection (plan v1.1 §3, §9.2) on development landscapes 7-12, primary regime, C2, L=3 tau_obs.
R6 lambda at N=64, m=4; members-only R1 lambda per N'. -> results/phys/p1d_frozen.json"""
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'code/phys')
import p1world as pw, p1c
lams = (3e-1, 1e-1, 3e-2, 1e-2, 1e-3)
NP = (8, 16, 32, 64, 128, 256, 512, 1024)
P = dict(pw.DEFAULTS); P['regimes'] = {'r': dict(obs_per_tauw=10, sigma=0.1)}
NOBS, BURN = 1000, 100
WIN = json.load(open('results/phys/p1c_frozen.json'))['W']

def one(a):
    ls, N, extra = a
    W = pw.World(ls, P); S = W.simulate(NOBS, 'r', np.random.default_rng(1000 + ls))
    f = pw.run_filters(W, S, lams); to = S['tau_obs']
    L = p1c.run_C(W, S, N, 1.0, 1.0, 3 * to, WIN * to, lams, 5000 + ls, 'C2', extra=extra, ms=(1, 2, 4, 8, 16))
    out = {}
    for l in lams:
        mM = f['CEIL_M'][l][BURN:].mean(); G = f['FLOOR'][l][BURN:].mean() - mM
        for r in L: out[f'{r}_{l}'] = float((L[r][l][BURN:].mean() - mM) / G)
    return dict(ls=ls, N=N, extra=extra, **out)

if __name__ == '__main__':
    NG = (4, 8, 16, 32, 64)
    jobs = [(ls, N, True) for N in NG for ls in range(7, 13)] + [(ls, N, False) for N in NP[::-1] for ls in range(7, 13)]
    with Pool(4) as pool:
        rows = pool.map(one, jobs)
    json.dump(rows, open('results/phys/p1d_select.json', 'w'), indent=0)
    md = lambda sel, k: float(np.median([r[k] for r in sel]))
    fr = {'R6_lam': {}, 'R1_lam': {}}
    for N in NG:
        s6 = [r for r in rows if r['extra'] and r['N'] == N]
        for m in (1, 2, 4, 8, 16):
            l6 = min(lams, key=lambda l: md(s6, f'R6m{m}_{l}'))
            fr['R6_lam'][f'{N}_{m}'] = l6
            print('R6', N, m, l6, f"{md(s6, f'R6m{m}_{l6}'):.3f}", flush=True)
    for N in NP:
        s = [r for r in rows if not r['extra'] and r['N'] == N]
        l1 = min(lams, key=lambda l: md(s, f'R1_{l}'))
        fr['R1_lam'][str(N)] = l1
        print(N, 'R1 best lam', l1, f"{md(s, f'R1_{l1}'):.3f}", ' R2_0.01', f"{md(s, 'R2_0.01'):.3f}", flush=True)
    json.dump(fr, open('results/phys/p1d_frozen.json', 'w'), indent=1)
