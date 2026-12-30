"""Post-hoc check (after ChatGPT's review): probes simulated as Gillespie chains vs exact draws.
Landscapes 61-66, N=64, m in (1,4,16), frozen lambda; 1000 observations."""
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'code/phys')
import p1world as pw, p1c
FR = json.load(open('results/phys/p1d_frozen.json')); WIN = json.load(open('results/phys/p1c_frozen.json'))['W']
lams = (3e-1, 1e-1, 3e-2, 1e-2, 1e-3); MS = (1, 4, 16)
P = dict(pw.DEFAULTS); P['regimes'] = {'r': dict(obs_per_tauw=10, sigma=0.1)}
def one(a):
    ls, sim = a
    W = pw.World(ls, P); S = W.simulate(1000, 'r', np.random.default_rng(1000 + ls)); b = 100
    f = pw.run_filters(W, S, lams); to = S['tau_obs']
    L = p1c.run_C(W, S, 64, 1.0, 1.0, 3 * to, WIN * to, lams, 5000 + ls, 'C2', extra=True, ms=MS, sim_probes=sim)
    o = {}
    for m in MS:
        l = FR['R6_lam'][f'64_{m}']; mM = f['CEIL_M'][l][b:].mean(); G = f['FLOOR'][l][b:].mean() - mM
        o[m] = (L[f'R6m{m}'][l][b:].mean() - mM) / G
    return ls, sim, o
with Pool(4) as pool:
    res = pool.map(one, [(ls, s) for ls in range(61, 67) for s in (False, True)])
for m in MS:
    a = [o[m] for ls, s, o in res if not s]; b = [o[m] for ls, s, o in res if s]
    print(f'm={m:2}: exact draws median {np.median(a):.3f} | simulated chains {np.median(b):.3f} | per-landscape diffs ' + ' '.join(f'{x-y:+.3f}' for x, y in zip(b, a)))
