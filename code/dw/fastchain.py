"""Numba version of the WG-k day loop in dw2run.py: k heat-bath sweeps, each followed by the Rao-Blackwellized
conditional probabilities pj = sigmoid(H + J * (number of congested neighbours)). Same random-number stream as
gibbs_k2 (one np.random.random(E) per sweep) and the same operation counts as the Python loop."""
import numpy as np
from numba import njit
from ts2core import sweep2


@njit(cache=True)
def wg_day(x, H, J, ptr, idx, order, k, ops, P, keep):
    E = x.shape[0]
    rb = np.zeros(E)
    nnz = ptr[E]
    for j in range(k):
        U = np.random.random(E)
        ops[1] += E
        sweep2(x, H, J, ptr, idx, order, U, ops)
        for e in range(E):
            s = 0.0
            for q in range(ptr[e], ptr[e + 1]):
                s += x[idx[q]]
            z = H[e] + J * s
            if z < -500.0:
                z = -500.0
            elif z > 500.0:
                z = 500.0
            pj = 1.0 / (1.0 + np.exp(-z))
            rb[e] += pj
            if keep:
                P[j, e] = pj
        ops[3] += E
        ops[0] += nnz
    return rb
