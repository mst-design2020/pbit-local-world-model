# 大きさを変えられる部屋：8×8で学んだネットワークを、学び直さずに16×16・32×32で使う。
# 部屋の決まり（滑って壁で止まる）は e22_core.Room と同じ。ネットワークに渡すのは周り3×3・速さ・手だけ（位置は渡さない）。
import numpy as np
from collections import deque
from e22_core import sample_groups, softmax, sig, DV, NA, NV
from local_rbm import YG, NY, R_VIEW

class BigRoom:
    def __init__(self, n, rng, obstacle_rate=0.15):
        self.n = n
        while True:
            obs = rng.random((n, n)) < obstacle_rate
            free = [(x, y) for x in range(n) for y in range(n) if not obs[x, y]]
            seen, best = set(), []
            for c in free:
                if c in seen: continue
                comp, q = [], deque([c]); seen.add(c)
                while q:
                    x, y = q.popleft(); comp.append((x, y))
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        m = (x + dx, y + dy)
                        if 0 <= m[0] < n and 0 <= m[1] < n and not obs[m] and m not in seen:
                            seen.add(m); q.append(m)
                if len(comp) > len(best): best = comp
            if len(best) >= n * n // 2: break
        self.obs = np.ones((n, n), bool)
        for c in best: self.obs[c] = False
        self.free = [x * n + y for (x, y) in best]
        self.NS = n * n * 9

    def blocked(self, x, y):
        return not (0 <= x < self.n and 0 <= y < self.n) or self.obs[x, y]

    def step(self, pos, vx, vy, a):
        x, y = divmod(pos, self.n)
        vx = int(np.clip(vx + DV[a][0], -1, 1)); vy = int(np.clip(vy + DV[a][1], -1, 1))
        if vx and not self.blocked(x + vx, y): x += vx
        else: vx = 0
        if vy and not self.blocked(x, y + vy): y += vy
        else: vy = 0
        return x * self.n + y, vx, vy

    def sid(self, pos, vx, vy): return (pos * 3 + vx + 1) * 3 + vy + 1
    def sdec(self, s):
        pos, r = divmod(s, 9); return pos, r // 3 - 1, r % 3 - 1

    def true_table(self):
        T = np.zeros((self.NS, NA), int)
        for s in range(self.NS):
            p, vx, vy = self.sdec(s)
            for a in range(NA): T[s, a] = self.sid(*self.step(p, vx, vy, a))
        return T

    def random_data(self, rng, n_steps, ep_len=50):
        S, A, S2 = [], [], []
        while len(S) < n_steps:
            pos = rng.choice(self.free); vx = vy = 0
            for _ in range(ep_len):
                a = int(rng.integers(NA)); p2, vx2, vy2 = self.step(pos, vx, vy, a)
                S.append(self.sid(pos, vx, vy)); A.append(a); S2.append(self.sid(p2, vx2, vy2))
                pos, vx, vy = p2, vx2, vy2
        return np.array(S[:n_steps]), np.array(A[:n_steps]), np.array(S2[:n_steps])

    def cond(self, S, A):
        out = np.zeros((len(S), 9 + 6 + NA))
        for i, (s, a) in enumerate(zip(S, A)):
            p, vx, vy = self.sdec(int(s)); x, y = divmod(p, self.n)
            out[i, :9] = [self.blocked(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
            out[i, 9 + vx + 1] = 1; out[i, 12 + vy + 1] = 1; out[i, 15 + a] = 1
        return out

    def y(self, S, S2):
        out = np.zeros((len(S), NY))
        for i, (s, s2) in enumerate(zip(S, S2)):
            p, _, _ = self.sdec(int(s)); p2, vx2, vy2 = self.sdec(int(s2))
            (x, y), (x2, y2) = divmod(p, self.n), divmod(p2, self.n)
            for g, v in enumerate([x2 - x, y2 - y, vx2, vy2]): out[i, 3 * g + int(np.clip(v, -1, 1)) + 1] = 1
        return out

    def sparse_table(self, P):
        """予想（ずれ・次の速さの各値が何割か）→ 各（状態・手）の行き先81通りとその確からしさ"""
        S = np.repeat(np.arange(self.NS), NA)
        idx = np.zeros((len(S), 81), int); pr = np.zeros((len(S), 81))
        for i, s in enumerate(S):
            p, _, _ = self.sdec(int(s)); x, y = divmod(p, self.n); j = 0
            for dx in range(3):
                for dy in range(3):
                    x2, y2 = min(max(x + dx - 1, 0), self.n - 1), min(max(y + dy - 1, 0), self.n - 1)
                    ok = (x2 == x + dx - 1) and (y2 == y + dy - 1)
                    for vx in range(3):
                        for vy in range(3):
                            idx[i, j] = self.sid(x2 * self.n + y2, vx - 1, vy - 1)
                            pr[i, j] = P[i, dx] * P[i, 3 + dy] * P[i, 6 + vx] * P[i, 9 + vy] * ok; j += 1
        pr /= pr.sum(1, keepdims=True)
        return idx.reshape(self.NS, NA, 81), pr.reshape(self.NS, NA, 81)

    def sparse_table_joint(self, J):
        """J：（状態・手）ごとの81通り（ずれx・ずれy・速さx・y）の確からしさ"""
        S = np.repeat(np.arange(self.NS), NA); idx = np.zeros((len(S), 81), int); pr = np.zeros((len(S), 81))
        for i, s in enumerate(S):
            p, _, _ = self.sdec(int(s)); x, y = divmod(p, self.n); j = 0
            for dx in range(3):
                for dy in range(3):
                    x2, y2 = min(max(x + dx - 1, 0), self.n - 1), min(max(y + dy - 1, 0), self.n - 1)
                    ok = (x2 == x + dx - 1) and (y2 == y + dy - 1)
                    for vx in range(3):
                        for vy in range(3):
                            idx[i, j] = self.sid(x2 * self.n + y2, vx - 1, vy - 1); pr[i, j] = J[i, j] * ok; j += 1
        pr = pr + 1e-12; pr /= pr.sum(1, keepdims=True)
        return idx.reshape(self.NS, NA, 81), pr.reshape(self.NS, NA, 81)

    def shortest(self, Tt, s0, gp):
        dist = {s0: 0}; q = deque([s0])
        while q:
            s = q.popleft()
            if self.sdec(s)[0] == gp: return dist[s]
            for a in range(NA):
                m = Tt[s, a]
                if m not in dist: dist[m] = dist[s] + 1; q.append(m)
        return None

    def pairs(self, Tt, rng, k, min_len=3):
        out = []
        while len(out) < k:
            a, b = rng.choice(self.free, 2, replace=False); s0 = self.sid(int(a), 0, 0)
            L = self.shortest(Tt, s0, int(b))
            if L is not None and L >= min_len: out.append((s0, int(b), L))
        return out


def wet_map(room, idx, pr, gp, rng, K, n_iter, start=None, extra=3):
    """濡れのp-bit（nure_plan.wet_map と同じ、行き先を81通りに絞った形）"""
    goal = np.array([room.sdec(s)[0] == gp for s in range(room.NS)])
    w = np.repeat(goal[None], K, 0).astype(np.float32)
    first = np.where(goal, 0, n_iter + 1)[None].repeat(K, 0).astype(float)
    pr32 = pr.astype(np.float32)
    for k in range(1, n_iter + 1):
        p = np.stack([(pr32 * w[c][idx]).sum(-1).max(-1) for c in range(K)])
        new = (rng.random(p.shape) < p) & (w == 0)
        first[new] = k; w[new] = 1
        if w.all(): break
        if start is not None:            # 今いる所が全部の写しで濡れたら、あと extra 回だけ広げて止める（その先は使わない）
            if w[:, start].all():
                extra -= 1
                if extra < 0: break
    return first.mean(0)


def run_wet(room, Tt, idx, pr, s0, gp, rng, K, n_iter, max_steps, check):
    idx = idx.copy(); pr = pr.copy(); D = wet_map(room, idx, pr, gp, rng, K, n_iter, s0); s = s0
    for k in range(max_steps):
        if room.sdec(s)[0] == gp: return True, k
        q = (pr[s] * D[idx[s]]).sum(-1); best = np.flatnonzero(q <= q.min() + 1e-9)
        a = int(rng.choice(best)); s2 = Tt[s, a]
        if check and idx[s, a][pr[s, a].argmax()] != s2:     # 予想と違った → 見た通りに書き換えて濡らし直す
            idx[s, a] = s2; pr[s, a] = 0; pr[s, a, 0] = 1
            D = wet_map(room, idx, pr, gp, rng, K, n_iter, s2)
        s = s2
    return room.sdec(s)[0] == gp, max_steps
