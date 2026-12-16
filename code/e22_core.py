# E22: p-bitのまね（ボルツマンのネットワーク）で玉の動きを学び・予想し・計画する
# ネットワークには物理の式を書かない。世界（Room.step）はネットワークの外の「本物」。
import numpy as np
from collections import deque

N = 8                     # 部屋の一辺
NP = N * N                # 位置の数
NV = 3                    # 速さ -1,0,+1
NA = 5                    # 手：0押さない 1上 2下 3左 4右
SD = NP + NV + NV         # 状態の0/1の長さ
NS = NP * NV * NV         # 状態の数
DV = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)]   # 手の定義（問いの定義：押す向き）





class Room:
    def __init__(self, rng, obstacle_rate=0.15):
        while True:
            obs = rng.random((N, N)) < obstacle_rate
            free = [(x, y) for x in range(N) for y in range(N) if not obs[x, y]]
            # いちばん大きくつながった所だけ残す
            seen, best = set(), []
            for c in free:
                if c in seen:
                    continue
                comp, q = [], deque([c]); seen.add(c)
                while q:
                    x, y = q.popleft(); comp.append((x, y))
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        n = (x + dx, y + dy)
                        if 0 <= n[0] < N and 0 <= n[1] < N and not obs[n] and n not in seen:
                            seen.add(n); q.append(n)
                if len(comp) > len(best):
                    best = comp
            if len(best) >= NP // 2:
                break
        self.obs = np.ones((N, N), bool)
        for c in best:
            self.obs[c] = False
        self.free = [x * N + y for (x, y) in best]

    def blocked(self, x, y):
        return not (0 <= x < N and 0 <= y < N) or self.obs[x, y]

    def step(self, pos, vx, vy, a):
        """pos 0..63, vx,vy は -1..1。押すと速さが変わり、滑って進み、壁で止まる。"""
        x, y = divmod(pos, N)
        vx = int(np.clip(vx + DV[a][0], -1, 1)); vy = int(np.clip(vy + DV[a][1], -1, 1))
        if vx and not self.blocked(x + vx, y):
            x += vx
        else:
            vx = 0
        if vy and not self.blocked(x, y + vy):
            y += vy
        else:
            vy = 0
        return x * N + y, vx, vy


def sid(pos, vx, vy):
    return (pos * NV + (vx + 1)) * NV + (vy + 1)


def sdec(s):
    pos, r = divmod(s, NV * NV)
    return pos, r // NV - 1, r % NV - 1


def enc_state(pos, vx, vy):
    v = np.zeros(SD); v[pos] = 1; v[NP + vx + 1] = 1; v[NP + NV + vy + 1] = 1
    return v


def true_table(room):
    """本物の次の状態（採点・上限用。ネットワークには渡さない）"""
    T = np.zeros((NS, NA), int)
    for s in range(NS):
        p, vx, vy = sdec(s)
        for a in range(NA):
            T[s, a] = sid(*room.step(p, vx, vy, a))
    return T


def shortest(room, Ttrue, start_s, goal_pos):
    """本物の世界で最短何手か（上限）"""
    dist = {start_s: 0}; q = deque([start_s])
    while q:
        s = q.popleft()
        if sdec(s)[0] == goal_pos:
            return dist[s]
        for a in range(NA):
            n = Ttrue[s, a]
            if n not in dist:
                dist[n] = dist[s] + 1; q.append(n)
    return None


def random_data(room, rng, n_steps, ep_len=50):
    S, A, S2 = [], [], []
    while len(S) < n_steps:
        pos = rng.choice(room.free); vx = vy = 0
        for _ in range(ep_len):
            a = int(rng.integers(NA))
            p2, vx2, vy2 = room.step(pos, vx, vy, a)
            S.append(sid(pos, vx, vy)); A.append(a); S2.append(sid(p2, vx2, vy2))
            pos, vx, vy = p2, vx2, vy2
    return np.array(S[:n_steps]), np.array(A[:n_steps]), np.array(S2[:n_steps])


STATE_ENC = np.stack([enc_state(*sdec(s)) for s in range(NS)])


ACT_ENC = np.eye(NA)


SGROUPS = [(0, NP), (NP, NP + NV), (NP + NV, SD)]


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True); e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def sample_groups(logits, groups, rng):
    """1つだけ1になる組ごとにギブスで1つ選ぶ（p-bitの組で作れる形）"""
    out = np.zeros_like(logits)
    for a, b in groups:
        p = softmax(logits[..., a:b])
        c = p.cumsum(-1); u = rng.random(p.shape[:-1] + (1,))
        idx = (u > c).sum(-1).clip(max=b - a - 1)
        np.put_along_axis(out[..., a:b], idx[..., None], 1.0, axis=-1)
    return out


def sig(z):
    return 1 / (1 + np.exp(-z))


class RBM:
    """見える側：[今の状態 70 | 手 5 | 次の状態 70]、隠れ側：0/1 H個（p-bitのまね）。
    学び：押さえた時（データ）と自由に揺らした時の『一緒に1になる度合い』の差（局所）。逆伝播なし。
    B は『今・手 ⇔ 次』の直接のつながり（Taylor・Hinton の条件付きRBMと同じ形）。"""
    def __init__(self, H, rng):
        self.H = H; self.rng = rng
        self.V = SD + NA + SD
        self.W = rng.normal(0, 0.01, (self.V, H)); self.bv = np.zeros(self.V); self.bh = np.zeros(H)
        self.B = np.zeros((SD + NA, SD))
        g = SGROUPS
        self.groups = g + [(SD, SD + NA)] + [(SD + NA + a, SD + NA + b) for a, b in g]

    def vis(self, S, A, S2):
        return np.concatenate([STATE_ENC[S], ACT_ENC[A], STATE_ENC[S2]], 1)


def groups_to_table(acc):
    """位置・速さの確からしさ → 次の状態576通りの確からしさ（組どうしは別々と見なす）"""
    pp, pvx, pvy = acc
    J = pp[:, :, None, None] * pvx[:, None, :, None] * pvy[:, None, None, :]
    return J.reshape(NS, NA, NS)


class MLP:
    def __init__(self, hidden, rng):
        self.rng = rng
        self.W1 = rng.normal(0, np.sqrt(2 / (SD + NA)), (SD + NA, hidden)); self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(1 / hidden), (hidden, SD)); self.b2 = np.zeros(SD)

    def forward(self, X):
        z = X @ self.W1 + self.b1; h = np.maximum(z, 0)
        return h, h @ self.W2 + self.b2

    def train(self, S, A, S2, epochs, lr=1e-3, batch=100):
        X = np.concatenate([STATE_ENC[S], ACT_ENC[A]], 1); Y = STATE_ENC[S2]; n = len(X)
        ps = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in ps]; v = [np.zeros_like(p) for p in ps]; t = 0
        for ep in range(epochs):
            perm = self.rng.permutation(n)
            for i in range(0, n, batch):
                idx = perm[i:i + batch]; x, y = X[idx], Y[idx]
                h, lg = self.forward(x)
                d = np.zeros_like(lg)
                for a, b in SGROUPS:
                    d[:, a:b] = softmax(lg[:, a:b]) - y[:, a:b]
                d /= len(x)
                gW2 = h.T @ d; gb2 = d.sum(0)
                dh = d @ self.W2.T * (h > 0)
                gW1 = x.T @ dh; gb1 = dh.sum(0)
                t += 1
                for j, (p, g) in enumerate(zip(ps, [gW1, gb1, gW2, gb2])):
                    m[j] = 0.9 * m[j] + 0.1 * g; v[j] = 0.999 * v[j] + 0.001 * g * g
                    p -= lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)

    def cond_table(self):
        S = np.repeat(np.arange(NS), NA); A = np.tile(np.arange(NA), NS)
        _, lg = self.forward(np.concatenate([STATE_ENC[S], ACT_ENC[A]], 1))
        return groups_to_table([softmax(lg[:, a:b]) for a, b in SGROUPS])


def plan_cem(table, s0, goal_pos, T, rng, n_cand=200, iters=6, n_elite=20, alpha=0.7):
    """候補をたくさん試して良いものに寄せる（V-JEPA 2と同じ探し方）。
    点数＝ネットワークの予想で、どこかの手でゴールのマスにいる確からしさの一番高い値。"""
    goal_mask = np.zeros(NS); goal_mask[[sid(goal_pos, vx, vy) for vx in (-1, 0, 1) for vy in (-1, 0, 1)]] = 1
    P = np.full((T, NA), 1 / NA)
    for _ in range(iters):
        acts = (rng.random((n_cand, T, 1)) > P.cumsum(1)[None]).sum(-1).clip(max=NA - 1)
        dist = np.zeros((n_cand, NS)); dist[:, s0] = 1
        score = np.zeros(n_cand)
        for k in range(T):
            nd = np.zeros_like(dist)
            for a in range(NA):
                m = acts[:, k] == a
                if m.any():
                    nd[m] = dist[m] @ table[:, a, :]
            dist = nd
            score = np.maximum(score, dist @ goal_mask)
        elite = acts[np.argsort(-score)[:n_elite]]
        newP = np.stack([np.bincount(elite[:, k], minlength=NA) / n_elite for k in range(T)])
        P = alpha * newP + (1 - alpha) * P
    return int(P[0].argmax()), n_cand * iters * T, float(1 - P[0].max())


def run_episode(room, Ttrue, s0, goal_pos, planner, max_steps):
    s = s0; steps = 0; cost = 0; doubts = []
    while steps < max_steps:
        if sdec(s)[0] == goal_pos:
            return True, steps, cost, doubts
        a, c, d = planner(s)
        cost += c; doubts.append(d)
        s = Ttrue[s, a]; steps += 1
    return sdec(s)[0] == goal_pos, steps, cost, doubts


def make_pairs(room, Ttrue, rng, n, min_len=3):
    out = []
    while len(out) < n:
        a, b = rng.choice(room.free, 2, replace=False)
        s0 = sid(int(a), 0, 0)
        L = shortest(room, Ttrue, s0, int(b))
        if L is not None and L >= min_len:
            out.append((s0, int(b), L))
    return out


def cond_table2(self, sweeps=40, burn=10, mf_init=True):
    rng = self.rng
    S = np.repeat(np.arange(NS), NA); A = np.tile(np.arange(NA), NS)
    cond = np.concatenate([STATE_ENC[S], ACT_ENC[A]], 1)
    Wc, Wn = self.W[:SD + NA], self.W[SD + NA:]
    bn = self.bv[SD + NA:] + cond @ self.B
    hc = cond @ Wc + self.bh
    if mf_init:   # 揺らし始めを、今と手だけから決める（次は分からないので0）
        nxt = sample_groups(sig(hc) @ Wn.T + bn, SGROUPS, rng)
    else:
        nxt = sample_groups(bn, SGROUPS, rng)
    acc = [np.zeros((len(S), b - a)) for a, b in SGROUPS]
    for t in range(sweeps):
        h = (rng.random((len(S), self.H)) < sig(hc + nxt @ Wn)).astype(float)
        lg = h @ Wn.T + bn
        nxt = sample_groups(lg, SGROUPS, rng)
        if t >= burn:
            for j, (a, b) in enumerate(SGROUPS):
                acc[j] += softmax(lg[:, a:b])
    return groups_to_table([x / (sweeps - burn) for x in acc])


def train_multi(self, S, A, S2, epochs, lr=0.3, batch=100, k=5, wd=1e-4, log=None, decay=True, back_pair=False):
    """押さえる所を変えて学ぶ：小さな束ごとに『次』『手』『今』のどれか1つだけを自由にして揺らし、
    データで押さえた時との差で直す（局所の決まり、逆伝播なし）。
    予想（次を自由）だけでなく、逆に回す時に要る『手を自由』『今を自由』の向きも学ぶ。"""
    rng = self.rng; X = self.vis(S, A, S2); n = len(X); c = SD + NA
    if not hasattr(self, 'B'):
        self.B = np.zeros((c, SD))
    parts = [self.groups[4:], [self.groups[3]], self.groups[:3]]   # 次・手・今
    spans = [(c, self.V), (SD, c), (0, SD)]
    if back_pair:   # 後ろ向きに使う形（今と手を一緒に自由）も入れる
        parts.append(self.groups[:4]); spans.append((0, c))
    mW = np.zeros_like(self.W); mbv = np.zeros_like(self.bv); mbh = np.zeros_like(self.bh); mB = np.zeros_like(self.B)
    lr0 = lr
    for ep in range(epochs):
        if decay:
            lr = lr0 * (1 - ep / epochs)
        perm = rng.permutation(n)
        for i in range(0, n, batch):
            v0 = X[perm[i:i + batch]]
            j = int(rng.integers(len(parts))); a0, b0 = spans[j]
            gj = [(a - a0, b - a0) for a, b in parts[j]]
            ph0 = sig(v0 @ self.W + self.bh)
            v = v0.copy(); ph = ph0
            for _ in range(k):
                h = (rng.random(ph.shape) < ph).astype(float)
                lg = h @ self.W.T + self.bv
                # 直接のつながり B（今・手 ⇔ 次）からの寄与
                if j == 0:
                    lg[:, c:] += v[:, :c] @ self.B
                else:
                    lg[:, :c] += v[:, c:] @ self.B.T
                v[:, a0:b0] = sample_groups(lg[:, a0:b0], gj, rng)
                ph = sig(v @ self.W + self.bh)
            gW = (v0.T @ ph0 - v.T @ ph) / len(v0) - wd * self.W
            gbv = v0.mean(0) - v.mean(0); gbh = ph0.mean(0) - ph.mean(0)
            gB = (v0[:, :c].T @ v0[:, c:] - v[:, :c].T @ v[:, c:]) / len(v0) - wd * self.B
            mW = 0.5 * mW + lr * gW; mbv = 0.5 * mbv + lr * gbv; mbh = 0.5 * mbh + lr * gbh; mB = 0.5 * mB + lr * gB
            self.W += mW; self.bv += mbv; self.bh += mbh; self.B += mB
        if log is not None:
            log(ep)


def _gibbs_free(rbm, v, free_groups, rng, sweeps, beta=1.0):
    """見える側 v のうち free_groups だけを揺らし、残りは押さえたまま（同じネットワーク、押さえる所を変える）"""
    c = SD + NA
    B = getattr(rbm, 'B', np.zeros((c, SD)))
    for _ in range(sweeps):
        h = (rng.random((len(v), rbm.H)) < sig(beta * (v @ rbm.W + rbm.bh))).astype(float)
        lg = h @ rbm.W.T + rbm.bv
        lg[:, c:] += v[:, :c] @ B
        lg[:, :c] += v[:, c:] @ B.T
        new = sample_groups(beta * lg, free_groups, rng)
        for a, b in free_groups:
            v[:, a:b] = new[:, a:b]
    return v


def _dec_states(X):
    p = X[:, :NP].argmax(1); vx = X[:, NP:NP + NV].argmax(1) - 1; vy = X[:, NP + NV:SD].argmax(1) - 1
    return (p * NV + vx + 1) * NV + vy + 1


def plan_bidir(rbm, s0, goal_pos, depth, rng, n_roll=64, sweeps=15):
    """逆にも回す：同じネットワークを
    ・前向き（今と手を押さえて、次を揺らす）で、今の状態からでたらめな手で先を予想
    ・後ろ向き（次を押さえて、今と手を揺らす）で、ゴールから『どこから来られるか』をさかのぼる
    両方の道すじが同じ状態で出会ったら、その道の最初の手に票を入れる。最初の手の多数決。"""
    c = SD + NA
    g = rbm.groups
    fwd_free, bwd_free = g[4:], g[:4]
    # 前向き
    first = rng.integers(NA, size=n_roll)
    cur = np.repeat(STATE_ENC[s0][None], n_roll, 0)
    fseen = {}   # 状態 -> {最初の手: 最短の深さ}
    for d in range(1, depth + 1):
        a = first if d == 1 else rng.integers(NA, size=n_roll)
        v = np.concatenate([cur, ACT_ENC[a], np.zeros((n_roll, SD))], 1)
        v[:, c:] = sample_groups(sig(v @ rbm.W + rbm.bh) @ rbm.W[c:].T + rbm.bv[c:], [(x - c, y - c) for x, y in fwd_free], rng)
        v = _gibbs_free(rbm, v, fwd_free, rng, sweeps)
        cur = v[:, c:]
        for s, a0 in zip(_dec_states(cur), first):
            fseen.setdefault(s, {}).setdefault(a0, d)
    # 後ろ向き：最後の位置だけゴールに押さえ、ほかはネットワークに任せて始める
    v = np.zeros((n_roll, rbm.V))
    v = sample_groups(np.zeros((n_roll, rbm.V)) + rbm.bv, g, rng)
    v[:, c:c + NP] = 0; v[:, c + goal_pos] = 1
    v = _gibbs_free(rbm, v, g[:4] + g[5:], rng, sweeps)        # 位置（ゴール）以外を揺らす
    bseen = {s: 0 for s in _dec_states(v[:, c:])}
    for d in range(1, depth + 1):
        for s in _dec_states(v[:, :SD]):
            bseen.setdefault(s, d)
        nv = np.zeros_like(v); nv[:, c:] = v[:, :SD]          # 1歩さかのぼる：今を次に置き直す
        nv[:, :c] = sample_groups(np.zeros((n_roll, c)) + rbm.bv[:c], bwd_free, rng)
        v = _gibbs_free(rbm, nv, bwd_free, rng, sweeps)
    votes = np.full(NA, np.inf)
    for s, firsts in fseen.items():
        if s in bseen:
            for a0, d in firsts.items():
                votes[a0] = min(votes[a0], d + bseen[s])
    # 出会った道の最短のもの（同点はネットワークの票の数で決める）
    if np.isfinite(votes).any():
        best = np.flatnonzero(votes == votes.min())
        a = int(rng.choice(best)); doubt = 1 - 1 / len(best)
    else:
        a = int(rng.integers(NA)); doubt = 1.0
    return a, 2 * n_roll * depth, float(doubt)   # 数え方：見た『状態と手の組』の数


def scent_map(rbm, goal_pos, depth, rng, n_roll=256, sweeps=15):
    """ゴールの『におい』：同じネットワークを後ろ向きに回して（次を押さえ、今と手を揺らす）、
    ゴールから何歩さかのぼって出てきた状態かを記録する。小さいほどゴールに近い。"""
    c = SD + NA; g = rbm.groups
    v = sample_groups(np.zeros((n_roll, rbm.V)) + rbm.bv, g, rng)
    v[:, c:c + NP] = 0; v[:, c + goal_pos] = 1
    v = _gibbs_free(rbm, v, g[:4] + g[5:], rng, sweeps)
    dist = {}
    for s in _dec_states(v[:, c:]):
        dist.setdefault(s, 0)
    for d in range(1, depth + 1):
        nv = np.zeros_like(v); nv[:, c:] = v[:, :SD]
        nv[:, :c] = sample_groups(np.zeros((n_roll, c)) + rbm.bv[:c], g[:4], rng)
        v = _gibbs_free(rbm, nv, g[:4], rng, sweeps)
        for s in _dec_states(v[:, :SD]):
            dist.setdefault(s, d)
    return dist


def make_scent_planner(rbm, goal_pos, depth, rng, n_roll=256, sweeps=15, k_pred=16):
    """におい案：におい（scent_map）は1回作って使い回す。
    毎手、5つの手それぞれで前向きに次を予想し（今と手を押さえて次を揺らす）、においの強い方を選ぶ。"""
    dist = scent_map(rbm, goal_pos, depth, rng, n_roll, sweeps)
    c = SD + NA; g = rbm.groups
    far = depth + 2
    build_cost = n_roll * (depth + 1)

    def planner(s):
        nonlocal build_cost
        v = np.zeros((NA * k_pred, rbm.V))
        v[:, :SD] = STATE_ENC[s]; v[:, SD:c] = np.repeat(ACT_ENC, k_pred, 0)
        v[:, c:] = sample_groups(sig(v @ rbm.W + rbm.bh) @ rbm.W[c:].T + rbm.bv[c:],
                                 [(x - c, y - c) for x, y in g[4:]], rng)
        v = _gibbs_free(rbm, v, g[4:], rng, sweeps)
        nxt = _dec_states(v[:, c:]).reshape(NA, k_pred)
        score = np.array([[dist.get(x, far) for x in row] for row in nxt]).mean(1)
        best = np.flatnonzero(score == score.min())
        a = int(rng.choice(best))
        cost = NA * k_pred + build_cost; build_cost = 0
        return a, cost, float(1 - 1 / len(best)) if score.min() < far else 1.0
    return planner, dist


def make_flow_planner(table, goal_pos, n_iter=20, fade=0.9, rng=None):
    """しみ込み版：ネットワークの予想の表（今と手を押さえて次を揺らして数えたもの）をパイプとして、
    ゴールから『着ける確からしさ』を繰り返し広げる（水がしみ込むように）。
    水は1歩進むごとに少し薄まる（fade）。だから近い所ほど濃い。毎手、濃さが一番高くなる手を選ぶ。"""
    goal = np.array([sdec(s)[0] == goal_pos for s in range(NS)], float)
    V = goal.copy()
    for _ in range(n_iter):
        Q = table @ V                      # (NS, NA)
        V = np.maximum(goal, fade * Q.max(1))
    build = [NS * NA * n_iter]          # 数え方：見た『状態と手の組』の数（作る時に1回だけ）

    def planner(s):
        q = table[s] @ V
        best = np.flatnonzero(q >= q.max() - 1e-12)
        a = int(best[0]) if rng is None else int(rng.choice(best))
        cost = NA + build[0]; build[0] = 0
        return a, cost, float(1 - 1 / len(best))
    return planner, V


RBM.train_multi = train_multi
RBM.cond_table = cond_table2
