"""h for 24x24, J=1.2 (prior marginal 0.3) by bisection with long Swendsen-Wang chains (CFTP on the prior is too slow here)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ts1core import make_grid, pair_list
from ts2core import sw_sweep2, nb_seed
F = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'h_prior.json')
out = json.load(open(F)); g = make_grid(24); E = g['E']; P = pair_list(g); deg = np.diff(g['ptr']).astype(float)
nb_seed(24); J = 1.2; lo, hi = -6.0, 0.0
for it in range(14):
    h = (lo + hi) / 2; x = np.zeros(E, np.int8); ops = np.zeros(5, np.int64); H = np.full(E, h); f = []
    for t in range(6000):
        sw_sweep2(x, H, J, P, deg, ops)
        if t >= 1000: f.append(x.mean())
    m = float(np.mean(f))
    print(it, h, m, flush=True)
    if m > 0.3: hi = h
    else: lo = h
out['24_%g' % J] = (lo + hi) / 2
json.dump(out, open(F, 'w'), indent=1); print('h', out['24_1.2'])
