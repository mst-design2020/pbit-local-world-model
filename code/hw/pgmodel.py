"""Bit-accurate software model of the generated p-bit Gibbs circuit (gen_pgibbs.py).

Same colouring, fixed point, sigmoid table, LFSR and update order as the Verilog.
"""
import numpy as np
from numba import njit
from gen_pgibbs import neighbours, colours, sigmoid_lut, LFSR_MASK, LUT_RANGE_LOG2


class Circuit:
    def __init__(self, n, F, LS=4, S=1):
        nb = neighbours(n)
        self.E = len(nb)
        self.F, self.LS, self.S = F, LS, S
        self.ptr = np.zeros(self.E + 1, np.int64)
        self.idx = np.array([f for s in nb for f in s], np.int64)
        for e, s in enumerate(nb):
            self.ptr[e + 1] = self.ptr[e] + len(s)
        self.col = np.array(colours(n), np.int64)
        self.lut = np.array(sigmoid_lut(LS), np.int64)
        self.h = np.zeros(self.E, np.int64)
        self.jt = np.zeros(7, np.int64)
        self.s = np.zeros(self.E, np.int64)
        self.lf = np.ones(self.E, np.int64)
        self.acc = np.zeros(self.E, np.int64)
        self.cycles = 0

    # host side quantisation (round to nearest, saturate to signed Q4.F)
    def quant(self, x):
        F = self.F
        return np.clip(np.rint(np.asarray(x, float) * (1 << F)), -(16 << F), (16 << F) - 1).astype(np.int64)

    def set_J(self, J):
        self.jt = self.quant(J * np.arange(7)); self.cycles += 7

    def set_h(self, H, idx=None):
        if idx is None:
            self.h = self.quant(H); self.cycles += self.E
        else:
            self.h[idx] = self.quant(H); self.cycles += len(idx)

    def set_seeds(self, seeds):
        self.lf = np.asarray(seeds, np.int64) & 0xFFFFFFFF; self.cycles += self.E

    def set_state(self, x):
        self.s = np.asarray(x, np.int64).copy(); self.cycles += self.E

    def clear_acc(self):
        self.acc[:] = 0; self.cycles += 1

    def run(self, k):
        _run(self.s, self.h, self.jt, self.lf, self.acc, self.ptr, self.idx, self.col, self.lut, self.F, self.LS, self.S, k)
        self.cycles += 4 * k + 1

    def marginals(self, k):
        return self.acc / (65536.0 * k)


@njit(cache=True)
def _run(s, h, jt, lf, acc, ptr, idx, col, lut, F, LS, S, k):
    E = s.shape[0]
    p = np.zeros(E, np.int64)
    for _ in range(k):
        for c in range(4):
            # combinational values are computed from the register state before the clock edge
            for e in range(E):
                if col[e] != c:
                    continue
                cnt = 0
                for j in range(ptr[e], ptr[e + 1]):
                    cnt += s[idx[j]]
                f = h[e] + jt[cnt]
                half = 1 << (LUT_RANGE_LOG2 + LS)
                t = f >> (F - LS)
                if t > half - 1:
                    a = 2 * half - 1
                elif t < -half:
                    a = 0
                else:
                    a = t + half
                p[e] = lut[a]
            for e in range(E):
                if col[e] != c:
                    continue
                r = (lf[e] >> 16) & 0xFFFF
                s[e] = 1 if r < p[e] else 0
                x = lf[e]
                for _s in range(S):
                    x = (x >> 1) ^ (0x80200003 if (x & 1) else 0)
                lf[e] = x
                acc[e] = (acc[e] + p[e]) & 0xFFFFFFFF
