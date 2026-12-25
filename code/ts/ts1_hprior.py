"""Find the prior field h giving marginal congestion probability 0.3 for each size and J
(exact enumeration for 3x3, exact column transfer for 8x8 via sampling, CFTP samples for 16x16).
Writes h_prior.json."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ts1core import make_grid, cftp, enumerate_states, pair_list, exact_logp

TARGET = 0.3
out = {}
np.random.seed(7)
for n in (3, 8, 16):
    g = make_grid(n); E = g['E']
    for J in (0.3, 0.8):
        lo, hi = -6.0, 2.0
        for it in range(30 if n == 3 else 16):
            h = (lo + hi) / 2
            if n == 3:
                X = enumerate_states(E); P = pair_list(g)
                m = (exact_logp(X, P, np.full(E, h), J) @ X).mean()
            else:
                ops = np.zeros(5, np.int64)
                m = np.mean([cftp(np.full(E, h), J, g['ptr'], g['idx'], g['order'], ops)[0].mean()
                             for _ in range(4000 if n == 8 else 1500)])
            if m > TARGET:
                hi = h
            else:
                lo = h
        out['%d_%g' % (n, J)] = (lo + hi) / 2
        print(n, J, out['%d_%g' % (n, J)], flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'h_prior.json'), 'w'), indent=1)
