# 新系列2の続き：「自分の周り」で覚えるネットワーク（共有の部分）＋「この場所の癖」（場所の部分）＋中間の値
# ネットワークの外から渡すのは、目に見えるもの（玉の周りの壁・障害物、速さ、手、位置）だけ。動きの式は書かない。
import numpy as np
from e22_core import *

R_VIEW = 1                                  # 周りを見る半径（手で決めた数。3×3）
NVIEW = (2 * R_VIEW + 1) ** 2
YG = [(0, 3), (3, 6), (6, 9), (9, 12)]      # 次に起きること：ずれx・ずれy・次の速さx・y（-1,0,1）
NY = 12


class SlipRoom(Room):
    """場所で決まりが違う部屋：見た目は同じだが、一部の床は滑らない（入ると速さが0になる）。"""
    def __init__(self, rng, obstacle_rate=0.15, sticky_rate=0.0):
        super().__init__(rng, obstacle_rate)
        self.sticky = np.zeros((N, N), bool)
        if sticky_rate > 0:
            for p in self.free:
                if rng.random() < sticky_rate:
                    self.sticky[divmod(p, N)] = True

    def step(self, pos, vx, vy, a):
        p2, vx2, vy2 = super().step(pos, vx, vy, a)
        if p2 != pos and self.sticky[divmod(p2, N)]:
            vx2 = vy2 = 0
        return p2, vx2, vy2


def view(room, pos):
    x, y = divmod(pos, N)
    return np.array([1.0 if room.blocked(x + dx, y + dy) else 0.0
                     for dx in range(-R_VIEW, R_VIEW + 1) for dy in range(-R_VIEW, R_VIEW + 1)])


def cond_vec(room, S, A, use_pos):
    out = []
    for s, a in zip(S, A):
        p, vx, vy = sdec(int(s))
        c = [view(room, p), np.eye(3)[vx + 1], np.eye(3)[vy + 1], ACT_ENC[a]]
        if use_pos:
            c.append(np.eye(NP)[p])
        out.append(np.concatenate(c))
    return np.array(out)


def y_vec(S, S2):
    out = np.zeros((len(S), NY))
    for i, (s, s2) in enumerate(zip(S, S2)):
        p, _, _ = sdec(int(s)); p2, vx2, vy2 = sdec(int(s2))
        (x, y), (x2, y2) = divmod(p, N), divmod(p2, N)
        for g, v in enumerate([x2 - x, y2 - y, vx2, vy2]):
            out[i, 3 * g + int(np.clip(v, -1, 1)) + 1] = 1
    return out


class LocRBM:
    """条件付きRBM（Taylor・Hinton 2006 の形）。条件 c（周り・速さ・手・[位置]）を押さえ、
    次に起きること y と隠れ h（0/1、p-bitのまね）を揺らす。学びは押さえた時と揺らした時の差（局所）。"""
    def __init__(self, nc, H, rng):
        self.rng = rng; self.H = H
        self.Wc = rng.normal(0, 0.01, (nc, H)); self.Wy = rng.normal(0, 0.01, (NY, H))
        self.B = np.zeros((nc, NY)); self.by = np.zeros(NY); self.bh = np.zeros(H)

    def gibbs(self, C, y, sweeps, acc_from=None):
        rng = self.rng; hc = C @ self.Wc + self.bh; yb = C @ self.B + self.by
        acc = np.zeros_like(y); n = 0
        for t in range(sweeps):
            h = (rng.random((len(C), self.H)) < sig(hc + y @ self.Wy)).astype(float)
            lg = h @ self.Wy.T + yb
            y = sample_groups(lg, YG, rng)
            if acc_from is not None and t >= acc_from:
                for a, b in YG:
                    acc[:, a:b] += softmax(lg[:, a:b])
                n += 1
        return y, (acc / max(n, 1))

    def train(self, C, Y, epochs, lr=0.1, batch=100, k=5, wd=1e-4):
        rng = self.rng; n = len(C); lr0 = lr
        for ep in range(epochs):
            lr = lr0 * (1 - ep / epochs)
            perm = rng.permutation(n)
            for i in range(0, n, batch):
                c, y0 = C[perm[i:i + batch]], Y[perm[i:i + batch]]
                ph0 = sig(c @ self.Wc + y0 @ self.Wy + self.bh)
                y, _ = self.gibbs(c, sample_groups(c @ self.B + self.by, YG, rng), k)
                ph = sig(c @ self.Wc + y @ self.Wy + self.bh)
                m = len(c)
                self.Wc += lr * ((c.T @ ph0 - c.T @ ph) / m - wd * self.Wc)
                self.Wy += lr * ((y0.T @ ph0 - y.T @ ph) / m - wd * self.Wy)
                self.B += lr * ((c.T @ y0 - c.T @ y) / m - wd * self.B)
                self.by += lr * (y0.mean(0) - y.mean(0)); self.bh += lr * (ph0.mean(0) - ph.mean(0))

    def table(self, room, use_pos, sweeps=200, burn=20):
        """中間の値：揺らしを sweeps 回続け、各組が何割その値だったか（時間平均）で予想の表を作る。"""
        S = np.repeat(np.arange(NS), NA); A = np.tile(np.arange(NA), NS)
        C = cond_vec(room, S, A, use_pos)
        y0 = sample_groups(C @ self.B + self.by, YG, self.rng)
        _, P = self.gibbs(C, y0, sweeps, acc_from=burn)
        T = np.zeros((NS * NA, NS))
        for i, s in enumerate(S):
            p, _, _ = sdec(int(s)); x, y = divmod(p, N)
            for dx in range(3):
                for dy in range(3):
                    x2, y2 = x + dx - 1, y + dy - 1
                    if not (0 <= x2 < N and 0 <= y2 < N):
                        continue
                    pp = P[i, dx] * P[i, 3 + dy]
                    T[i, [sid(x2 * N + y2, vx - 1, vy - 1) for vx in range(3) for vy in range(3)]] += \
                        pp * np.outer(P[i, 6:9], P[i, 9:12]).ravel()
        T /= T.sum(1, keepdims=True)
        unsure = 1 - np.stack([P[:, a:b].max(1) for a, b in YG], 1).min(1)   # 自信のなさ（中間の値から）
        return T.reshape(NS, NA, NS), unsure.reshape(NS, NA)


import itertools
YALL = np.array([np.concatenate([np.eye(3)[i] for i in c]) for c in itertools.product(range(3), repeat=4)])   # 81通り


def softplus(z):
    return np.logaddexp(0, z)


def train_avg(self, C, Y, epochs, lr=0.1, batch=100, wd=1e-4):
    """中間の値で学ぶ：揺らした側を1回の0/1でなく、ずっと揺らし続けた時の平均（各通りが何割出るか）で数える。
    ここでは揺らしを無限に続けた極限の平均を、81通りを並べて直接出す（p-bitなら長く揺らして時間平均を取る所）。"""
    rng = self.rng; n = len(C); lr0 = lr
    for ep in range(epochs):
        lr = lr0 * (1 - ep / epochs)
        perm = rng.permutation(n)
        for i in range(0, n, batch):
            c, y0 = C[perm[i:i + batch]], Y[perm[i:i + batch]]; m = len(c)
            hc = c @ self.Wc + self.bh                                  # (m,H)
            act = hc[:, None, :] + (YALL @ self.Wy)[None]               # (m,81,H)
            negF = YALL @ self.by + (c @ self.B) @ YALL.T + softplus(act).sum(-1)   # (m,81)
            p = softmax(negF)                                           # 各通りが何割出るか
            ph_all = sig(act)
            Ey = p @ YALL                                               # (m,12)
            Eh = np.einsum('mk,mkh->mh', p, ph_all)
            Eyh = np.einsum('mk,ky,mkh->yh', p, YALL, ph_all) / m
            ph0 = sig(hc + y0 @ self.Wy)
            self.Wc += lr * ((c.T @ ph0 - c.T @ Eh) / m - wd * self.Wc)
            self.Wy += lr * (y0.T @ ph0 / m - Eyh - wd * self.Wy)
            self.B += lr * ((c.T @ y0 - c.T @ Ey) / m - wd * self.B)
            self.by += lr * (y0.mean(0) - Ey.mean(0)); self.bh += lr * (ph0.mean(0) - Eh.mean(0))


LocRBM.train_avg = train_avg
