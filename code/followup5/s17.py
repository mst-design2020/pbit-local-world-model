# s17 (planned 2026-12-10, not run yet): better change gauges outside the network, same network and same courses as s16.
# B: accumulated surprise per cell (CUSUM, Page 1954): S = max(0, S + log(L_uniform / L_belief)) at each observation of the cell;
#    the line is log((1-h)/h), the same posterior-odds line as the s16 flag (c > 1/2), so no new hand-set number.
# A: neighbourhood pooling (after spatial change-point detection, Knoblauch & Damoulas 2018): the sum of S over the cells in the
#    view window (already 5x5) is compared with the same line; wind levels are spatially smooth, so a band changes many nearby cells.
# On a flag, the cell's belief is recomputed from a uniform start using the observations of its current CUSUM run.
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s16
from s16 import Belief


class GaugeBelief(Belief):
    def __init__(self, room, cfg, P_model):
        super().__init__(room, cfg, P_model)
        self.mode = cfg['gauge']                    # 'B' or 'AB'
        self.S = np.zeros((room.n, room.n)); self.runs = {}; self.extra_flags = []

    def _lik(self, mid, landed):
        r = self.room; tx, ty = mid[0] + r.DX, mid[1] + r.DY
        ok = (tx >= 0) & (tx < r.n) & (ty >= 0) & (ty < r.n); ok[ok] &= ~self.obs[tx[ok], ty[ok]]
        tx = np.where(ok, tx, mid[0]); ty = np.where(ok, ty, mid[1]); hit = (tx == landed[0]) & (ty == landed[1])
        return self.P[:, hit].sum(-1) + 1e-12

    def _reset(self, cell):
        post = np.full(self.L, 1.0 / self.L)
        for lik in self.runs.get(cell, []): post = post * lik; post /= post.sum()
        self.b[cell] = post; self.S[cell] = 0.0; self.runs[cell] = []

    def feel(self, mid, landed):
        lik = self._lik(mid, landed); b = self.b[mid]; Lb = float(b @ lik); Lu = float(lik.mean())
        c = super().feel(mid, landed)              # same forgetful filter and h as s16
        self.S[mid] = max(0.0, self.S[mid] + np.log(Lu / Lb))
        self.runs[mid] = (self.runs.get(mid, []) + [lik]) if self.S[mid] > 0 else []
        h = self.h; line = np.log((1 - h) / h); self.extra_flags = []
        if self.S[mid] > line:
            self._reset(mid); self.extra_flags.append(int(self.room.sid[mid]))
        if self.mode == 'AB':
            v = self.view; n = self.room.n
            x0, x1, y0, y1 = max(mid[0] - v, 0), min(mid[0] + v + 1, n), max(mid[1] - v, 0), min(mid[1] + v + 1, n)
            if self.S[x0:x1, y0:y1].sum() > line:
                for x in range(x0, x1):
                    for y in range(y0, y1):
                        if self.S[x, y] > 0 and not self.obs[x, y]:
                            self._reset((x, y)); self.extra_flags.append(int(self.room.sid[x, y]))
        return c


# run: python s16.py --gauge AB ... (same options as s16; use a separate --out)
