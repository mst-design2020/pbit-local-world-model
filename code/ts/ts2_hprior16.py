"""h_prior for the TS1s screen (16x16, J=1.0, 1.2), same bisection as ts1_hprior.py; adds keys to h_prior.json."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ts1core import make_grid, cftp
F = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'h_prior.json')
out = json.load(open(F)); np.random.seed(16); g = make_grid(16); E = g['E']
for J in (1.0, 1.2):
    lo, hi = -6.0, 2.0; t = time.time(); Ts = []
    for it in range(16):
        h = (lo + hi) / 2; ops = np.zeros(5, np.int64); ms = []
        for _ in range(1500):
            x, T, _ = cftp(np.full(E, h), J, g['ptr'], g['idx'], g['order'], ops); ms.append(x.mean()); Ts.append(T)
        if np.mean(ms) > 0.3: hi = h
        else: lo = h
    out['16_%g' % J] = (lo + hi) / 2
    print(J, out['16_%g' % J], 'T mean %.1f max %d' % (np.mean(Ts), max(Ts)), '%.0fs' % (time.time() - t), flush=True)
json.dump(out, open(F, 'w'), indent=1)
