# s9（12-07）：行き先が何百通りもある世界で、引くだけのp-bit道探しは正確な計算より手間が少ないか。
# 世界：16×16の部屋（岩あり）。手（止まる・上下左右に1マス）の後、その場所の「風の強さ」に応じて
#   ずれ (dx,dy)（各 -R..R、(2R+1)^2 通り）が起きる＝確率的な共通外乱（風）。ずれた先が岩・外なら、手だけの先（そこも岩なら元の所）に止まる。
#   風の強さは部屋ごとのなめらかな乱数の地図（強い所・弱い所がある）。強い所では行き先が何百通りにも広がる。
# 学ぶ：普通のAI（その場の風の強さの段 → ずれ (2R+1)^2 通りの割合）を、でたらめに動いた記録で学ぶ。
# 道探し（全部、普通のAIの予想の表の上で。同じ行き先にまとまる所はまとめる）：
#   vi_full  正確な計算（k歩以内に着ける確からしさの値反復、行き先を全部足す）
#   vi_keep  捨てる工夫：(状態,手)ごとに確からしさの大きい行き先から合計 keep まで残して足す
#   pbit_s   引くだけの濡れのp-bit：写しK個、各写しは選んだ手の行き先を1つ引いてその0/1を写す（全部は足さない）。
#            手は、手ごとにM個の行き先を引いて写しの平均（中間の値）を読み比べて選ぶ（全写し共通、s6の直しと同じ形）。
#   pbit_sum 足す版の濡れのp-bit（s6 wet_pbit2 と同じ：手は平均で全部足して選ぶ、各写しの確からしさは全部足す）
#   true_vi  本物の世界での正確な計算（上限）
# 動く時：どの方法も「自分の表 R_k」から、今いる所だけ行き先を全部足して手を選ぶ（全方法同じ規則、数は別に数える）。
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../followup'))
from anydir import MLP

ACT = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]]); NA = 5


def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def smooth(rng, n, passes):
    f = rng.random((n, n))
    for _ in range(passes):
        g = np.pad(f, 1, mode='edge'); f = sum(g[1 + i:n + 1 + i, 1 + j:n + 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9
    f = (f - f.min()) / (f.max() - f.min() + 1e-12); return f


class WindRoom:
    """問いの定義：岩の割合 rock、風の段 levels（σの並び、先に固定）、ずれの最大 R"""
    def __init__(s, seed, cfg):
        rng = np.random.default_rng(seed); n = cfg['n']; s.n, s.R = n, cfg['R']
        s.obs = rng.random((n, n)) < cfg['rock']
        f = smooth(rng, n, cfg['smooth'])
        L = len(cfg['levels']); s.lev = np.minimum((f * L).astype(int), L - 1)   # 段 0..L-1（なめらかな地図を等間隔に切る）
        s.sig = np.array(cfg['levels'])[s.lev]
        # つながっている一番大きな場所だけ使う
        free = ~s.obs; comp = -np.ones((n, n), int); best = None; c = 0
        for i in range(n):
            for j in range(n):
                if free[i, j] and comp[i, j] < 0:
                    st = [(i, j)]; comp[i, j] = c; cells = []
                    while st:
                        a, b = st.pop(); cells.append((a, b))
                        for d in ACT[1:]:
                            x, y = a + d[0], b + d[1]
                            if 0 <= x < n and 0 <= y < n and free[x, y] and comp[x, y] < 0: comp[x, y] = c; st.append((x, y))
                    if best is None or len(cells) > len(best): best = cells
                    c += 1
        s.obs[:] = True
        for a, b in best: s.obs[a, b] = False
        s.cells = [tuple(x) for x in best]; s.cells.sort(); s.sid = {p: k for k, p in enumerate(s.cells)}; s.NS = len(s.cells)
        d = np.arange(-s.R, s.R + 1); s.DX, s.DY = np.meshgrid(d, d, indexing='ij'); s.DX = s.DX.ravel(); s.DY = s.DY.ravel(); s.NO = len(s.DX)

    def free(s, x, y):
        return 0 <= x < s.n and 0 <= y < s.n and not s.obs[x, y]

    def land(s, p, a, dx, dy):
        x, y = p[0] + ACT[a][0], p[1] + ACT[a][1]
        if not s.free(x, y): x, y = p
        if s.free(x + dx, y + dy): return (x + dx, y + dy)
        return (x, y)

    def drift_prob(s, sig):
        q = np.exp(-(s.DX ** 2 + s.DY ** 2) / (2 * sig ** 2)); return q / q.sum()



def lev_onehot(L, lev):
    x = np.zeros(L); x[lev] = 1; return x


def train_nn(cfg, rng):
    """でたらめに動いた記録（岩に当たらなかった時のずれ）から、風の段 → ずれの割合 を学ぶ"""
    L = len(cfg['levels']); X, T = [], []
    for r in range(cfg['n_rooms']):
        room = WindRoom(10_000 + r, cfg)
        for _ in range(cfg['steps_per_room']):
            p = room.cells[rng.integers(room.NS)]; a = rng.integers(NA)
            x, y = p[0] + ACT[a][0], p[1] + ACT[a][1]
            if not room.free(x, y): x, y = p
            q = room.drift_prob(room.sig[x, y]); j = rng.choice(room.NO, p=q)
            if room.free(x + room.DX[j], y + room.DY[j]):      # 岩に当たった時はずれが見えないので使わない
                X.append(lev_onehot(L, room.lev[x, y])); T.append(j)
    X = np.array(X); T = np.eye(room.NO)[np.array(T)]
    net = MLP(L, room.NO, cfg['mlp_hidden'], rng); one = np.ones(len(X))
    for e in range(cfg['mlp_epochs']):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), 200):
            b = perm[i:i + 200]; net.fit_batch(X[b], T[b], [(0, room.NO, one[b])], lr=3e-3)
    return net


def build_tables(room, net, cfg):
    """手の後の場所の風の段で、ずれの割合が決まる。普通のAIの予想表と本物の表。"""
    L = len(cfg['levels'])
    P_nn = softmax(net.logits(np.eye(L)))            # 段ごとのずれの割合（L×NO）
    P_nn[P_nn < cfg['p_floor']] = 0; P_nn /= P_nn.sum(-1, keepdims=True)   # ごく小さい割合は0に（表を作る手間のため、先に固定した数）
    P_true = np.stack([room.drift_prob(sg) for sg in cfg['levels']])
    out = {}
    for name, P in (('nn', P_nn), ('true', P_true)):
        rows = []; mx = 0
        for k, p in enumerate(room.cells):
            r = []
            for a in range(NA):
                x, y = p[0] + ACT[a][0], p[1] + ACT[a][1]
                if not room.free(x, y): x, y = p
                q = P[room.lev[x, y]]; dest = {}
                for j in np.nonzero(q > 0)[0]:
                    t = room.sid[room.land(p, a, room.DX[j], room.DY[j])]; dest[t] = dest.get(t, 0) + q[j]
                it = sorted(dest.items(), key=lambda z: -z[1]); r.append(it); mx = max(mx, len(it))
            rows.append(r)
        idx = np.zeros((room.NS, NA, mx), np.int32); pr = np.zeros((room.NS, NA, mx)); nd = np.zeros((room.NS, NA), int)
        for k in range(room.NS):
            for a in range(NA):
                it = rows[k][a]; nd[k, a] = len(it)
                idx[k, a, :len(it)] = [t for t, _ in it]; idx[k, a, len(it):] = k; pr[k, a, :len(it)] = [v for _, v in it]
        out[name] = (idx, pr, nd)
    return out


def goal_set(room, gp):
    """ゴール＝船着き場：ゴールのマスとその周り8マスのうち空いている所（問いの定義）"""
    g = np.zeros(room.NS, bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            q = (gp[0] + dx, gp[1] + dy)
            if q in room.sid: g[room.sid[q]] = True
    return g


# ---- 道探し：どれも R[k][s]＝k歩以内に着ける確からしさ（の見積もり）を返す ----
def vi(idx, pr, g, H):
    R = [g.astype(float)]
    for k in range(H):
        v = (pr * R[-1][idx]).sum(-1).max(-1); v[g] = 1; R.append(v)
    return np.array(R)


def keep_table(idx, pr, nd, keep):
    """捨てる工夫：大きい順に合計 keep まで残し、足して1に直す（pr は大きい順に並んでいる）"""
    c = np.cumsum(pr, -1); m = (c - pr) < keep          # その行き先を入れる前の合計が keep 未満なら残す
    p2 = np.where(m, pr, 0); p2 /= p2.sum(-1, keepdims=True); return p2, int(m.sum())


def pbit_sampled(idx, pr, g, H, K, M, rng):
    """引くだけの濡れのp-bit。手：手ごとにM個引いて写しの平均を読む。広げる：各写しが選んだ手の行き先を1つ引いて0/1を写す。"""
    NS = len(g); cdf = np.cumsum(pr, -1); cdf[..., -1] = 1.0; ar = np.arange(NS)
    def draw(a_of, n):
        u = rng.random((NS, n)); c = cdf[ar, a_of]
        j = np.empty((NS, n), int)
        for i in range(n): j[:, i] = np.minimum((u[:, i:i + 1] > c).sum(-1), c.shape[1] - 1)
        return idx[ar[:, None], a_of[:, None], j]
    w = np.repeat(g[None], K, 0); R = [w.mean(0)]
    for k in range(H):
        avg = R[-1]
        Q = np.stack([avg[draw(np.full(NS, a), M)].mean(-1) for a in range(NA)], -1)
        a_of = Q.argmax(-1); nxt = draw(a_of, K)
        w = w[np.arange(K)[None, :], nxt].T; w[:, g] = True; R.append(w.mean(0))
    return np.array(R, float)


def pbit_summed(idx, pr, nd, g, H, K, rng):
    NS = len(g); w = np.repeat(g[None], K, 0).astype(float); R = [w.mean(0)]; ar = np.arange(NS); terms = 0
    for k in range(H):
        a = (pr * R[-1][idx]).sum(-1).argmax(-1); ii = idx[ar, a]; pp = pr[ar, a]
        terms += int(nd.sum()) + K * int(nd[ar, a].sum())   # 手を選ぶ（全部足す＝値反復1回分）＋写しK個の濡らす強さ
        p = np.stack([(pp * w[c][ii]).sum(-1) for c in range(K)])
        w = (rng.random(p.shape) < p).astype(float); w[:, g] = 1; R.append(w.mean(0))
    return np.array(R), terms


def bfs(room, s0, g):
    dist = {s0: 0}; q = [s0]
    while q:
        s = q.pop(0); p = room.cells[s]
        if g[s]: return dist[s]
        for a in range(1, NA):
            t = (p[0] + ACT[a][0], p[1] + ACT[a][1])
            if t in room.sid and room.sid[t] not in dist: dist[room.sid[t]] = dist[s] + 1; q.append(room.sid[t])
    return None


def episode(nidx, npr, tidx, tpr, R, g, s0, H, rng, tie_rng):
    s = s0
    for t in range(H):
        if g[s]: return 1
        left = H - t; Rk = R[min(left - 1, len(R) - 1)]
        q = (npr[s] * Rk[nidx[s]]).sum(-1); best = np.flatnonzero(q >= q.max() - 1e-12); a = best[tie_rng.integers(len(best))]
        j = rng.choice(tpr.shape[2], p=tpr[s, a]); s = tidx[s, a, j]
    return int(g[s])


def eval_room(seed, net, cfg, n_q, n_rep):
    room = WindRoom(seed, cfg); T = build_tables(room, net, cfg)
    nidx, npr, nnd = T['nn']; tidx, tpr, tnd = T['true']
    rng = np.random.default_rng(seed + 7)
    p2, nkeep = keep_table(nidx, npr, nnd, cfg['keep'])
    stats = dict(NS=room.NS, mean_distinct=float(nnd.mean()), max_distinct=int(nnd.max()), mean_kept=nkeep / (room.NS * NA),
                 windy_mean_distinct=float(nnd[[room.sid[p] for p in room.cells if room.lev[p] == len(cfg['levels']) - 1]].mean()) if (room.lev == len(cfg['levels']) - 1).any() else None)
    res = {m: [] for m in cfg['methods']}; nq = 0; tries = 0
    terms = {m: 0 for m in cfg['methods']}
    while nq < n_q and tries < 50 * n_q:
        tries += 1
        s0 = rng.integers(room.NS); gp = room.cells[rng.integers(room.NS)]; g = goal_set(room, gp)
        if g[s0]: continue
        L = bfs(room, s0, g)
        if L is None or L < cfg['min_L']: continue
        H = int(np.ceil(L * cfg['slack_mult'])) + cfg['slack_add']
        nq += 1; Rs = {}
        for m in cfg['methods']:
            if m == 'vi_full': Rs[m] = vi(nidx, npr, g, H); terms[m] += H * int(nnd.sum())
            elif m == 'vi_keep': Rs[m] = vi(nidx, p2, g, H); terms[m] += H * nkeep
            elif m == 'true_vi': Rs[m] = vi(tidx, tpr, g, H)
            elif m.startswith('pbit_sK'):
                K = int(m.split('K')[1]); Rs[m] = pbit_sampled(nidx, npr, g, H, K, cfg['M'], rng); terms[m] += H * room.NS * (K + NA * cfg['M']) + int(nnd.sum())   # 引くための表を作る手間（1回）も足す
            elif m.startswith('pbit_sum'):
                K = int(m.split('K')[1]); Rs[m], tt = pbit_summed(nidx, npr, nnd, g, H, K, rng); terms[m] += tt
        for m in cfg['methods']:
            ti, tp = (tidx, tpr) if m == 'true_vi' else (nidx, npr)
            ok = [episode(ti, tp, tidx, tpr, Rs[m], g, s0, H, np.random.default_rng(1000 * nq + r), np.random.default_rng(77 + r)) for r in range(n_rep)]
            res[m].append(np.mean(ok))
    out = dict(stats=stats, n_q=nq, success={m: float(np.mean(v)) for m, v in res.items()}, terms_per_q={m: terms[m] / max(nq, 1) for m in cfg['methods']},
               setup_terms=int(nnd.sum()))
    return out


CFG = dict(n=16, R=8, rock=0.15, smooth=3, levels=[0.3, 0.7, 1.2, 1.8, 2.5, 3.2], p_floor=1e-4, n_rooms=20, steps_per_room=3000,
           mlp_hidden=64, mlp_epochs=30, keep=0.99, M=4, min_L=6, slack_mult=1.5, slack_add=2,
           methods=['true_vi', 'vi_full', 'vi_keep', 'pbit_sK8', 'pbit_sK32', 'pbit_sumK8'])

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--rooms', default='0'); ap.add_argument('--nq', type=int, default=20); ap.add_argument('--rep', type=int, default=20)
    ap.add_argument('--out', default='dev'); ap.add_argument('--set', default='')
    a = ap.parse_args(); cfg = dict(CFG)
    if a.set: cfg.update(json.loads(a.set))
    os.makedirs(os.path.join(HERE, a.out), exist_ok=True)
    rng = np.random.default_rng(0); t0 = time.time(); net = train_nn(cfg, rng); print('trained', time.time() - t0, flush=True)
    allr = {}
    for r in [int(x) for x in a.rooms.split(',')]:
        t0 = time.time(); o = eval_room(r, net, cfg, a.nq, a.rep); o['sec'] = time.time() - t0; allr[r] = o
        print(r, json.dumps(o), flush=True)
    json.dump(dict(cfg=cfg, rooms=allr), open(os.path.join(HERE, a.out, 'result.json'), 'w'), indent=1)
