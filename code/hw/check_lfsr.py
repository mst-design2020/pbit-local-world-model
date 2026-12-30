"""Correlation of the per-p-bit random streams used by the circuit: lag-1 autocorrelation within
a stream (successive draws of one p-bit) and correlation between streams of different p-bits
(seeds from one generator), for S = 1 and S = 16 LFSR steps per draw.
usage: python check_lfsr.py [E] [T]"""
import sys, numpy as np
E = int(sys.argv[1]) if len(sys.argv) > 1 else 112
T = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
rs = np.random.RandomState(0)
for S in (1, 16):
    x = rs.randint(1, 2 ** 32 - 1, E, dtype=np.int64)
    U = np.empty((T, E))
    for t in range(T):
        U[t] = ((x >> 16) & 0xFFFF) / 65536.0
        for _ in range(S):
            x = (x >> 1) ^ np.where(x & 1, 0x80200003, 0)
    Z = (U - U.mean(0)) / U.std(0)
    ac = (Z[1:] * Z[:-1]).mean(0)
    C = (Z.T @ Z) / T; off = C[~np.eye(E, dtype=bool)]
    print('S=%2d  lag-1 autocorrelation mean %.3f (min %.3f, max %.3f) | cross-stream corr |r| mean %.4f max %.4f (iid ref ~%.4f)'
          % (S, ac.mean(), ac.min(), ac.max(), np.abs(off).mean(), np.abs(off).max(), np.sqrt(2 / np.pi / T)))
