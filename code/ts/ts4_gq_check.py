"""TS4 check (descriptive): is the exact Ising posterior invariant under the event-driven update GQ?
Small line-graph Ising (3x3 grid road network), exact enumeration; GQ is applied repeatedly with a fixed seed set
(as on a day when the same path is observed); compare the long-run state distribution with the exact one."""
import os, sys, json, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ts1core import make_grid
from ts2core import gibbs_event, gibbs_k2, nb_seed
g = make_grid(3); E = g['E']; ptr, idx, order = g['ptr'], g['idx'], g['order']
J = 1.2; rs = np.random.RandomState(1); H = rs.normal(-1.0, 0.7, E)
S = np.array(list(itertools.product([0, 1], repeat=E)), dtype=np.int8)
en = S @ H + 0.5 * J * np.array([sum(s[e] * s[idx[q]] for e in range(E) for q in range(ptr[e], ptr[e + 1])) for s in S])
pi = np.exp(en - en.max()); pi /= pi.sum()
code = lambda x: int(''.join(map(str, x)), 2)
res = {}
N = 400000
for name in ('GQ', 'G1'):
    nb_seed(7); np.random.seed(7)
    x = (np.random.random(E) < 0.3).astype(np.int8); ops = np.zeros(5, np.int64)
    cnt = np.zeros(len(S))
    seeds = np.arange(0, E, 3, dtype=np.int64)   # fixed subset of edges, every 3rd edge
    for t in range(N):
        if name == 'GQ':
            gibbs_event(x, H, J, ptr, idx, seeds, ops)
        else:
            gibbs_k2(x, H, J, ptr, idx, order, 1, ops)
        if t >= 1000:
            cnt[code(x)] += 1
    p = cnt / cnt.sum()
    res[name] = dict(TV=float(0.5 * np.abs(p - pi).sum()),
                     marg_maxerr=float(np.abs(p @ S - pi @ S).max()))
res['E'] = E
print(res)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'ts', 'ts4_gq_check.json'), 'w'), indent=1)
