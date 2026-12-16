# 続き（s5）：一緒に滑る玉が何個もある世界。1つのp-bitのネットワークが、どこを押さえても残りを「一緒に」答えられるか。
# 世界（問いの定義、数は手で決めたもの）：8×8の部屋に玉 NB 個、同じ手が全部にかかる。玉どうしはぶつからない。
#   1歩ごとに見えない「床の具合」：DAY の割合で「よく滑る」。よく滑る時は押しが SLICK の割合で効かず、普段は CALM。
#   押しが効かない玉は、手 0（押さない）と同じ動きをする。
# ネットワークに渡すもの：各玉の周り3×3（いつも押さえる）と、組（各玉の速さx・y、手、各玉のずれx・y・次の速さx・y）。
# ネットワークには「玉が3個」「床の具合」などの作りは書かない（組を並べただけ）。
import sys, os, json, time, itertools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from e22_core import softmax, sig, NA
from big import BigRoom

CFG = dict(NB=3, DAY=0.3, SLICK=0.8, CALM=0.05, n_rooms=4, steps_per_room=20000, H=256, K=20, epochs=20, lr=0.003,
           p_clamp=0.5, mf_iters=100, sweeps=200, burn=20, betas='1,.8,.65,.5,.4,.3,.2',
           mlp_hidden=256, mlp_epochs=30, test_rooms=4, test_steps=1000, n_eval=3000, neg='data', mf_train=20, load='')


def layout(NB):
    """組の並び：手、玉ごとに（速さx, 速さy, ずれx, ずれy, 次の速さx, 次の速さy）"""
    G = [NA]; names = ['a']
    for b in range(NB):
        for nm in ['vx', 'vy', 'dx', 'dy', 'vx2', 'vy2']:
            G.append(3); names.append(f'{nm}{b}')
    return G, names


class World:
    def __init__(s, room, cfg, rng):
        s.room, s.cfg, s.rng, s.NB = room, cfg, rng, cfg['NB']

    def slip_probs(s):
        return s.cfg['SLICK'], s.cfg['CALM'], s.cfg['DAY']

    def step_all(s, balls, a):
        slick = s.rng.random() < s.cfg['DAY']; pf = s.cfg['SLICK'] if slick else s.cfg['CALM']; out = []
        for (p, vx, vy) in balls:
            aa = 0 if (a and s.rng.random() < pf) else a
            out.append(s.room.step(p, vx, vy, aa))
        return out

    def rollout(s, n, ep_len=50):
        X = []   # (views[NB,9], a, balls, balls2)
        while len(X) < n:
            balls = [(int(s.rng.choice(s.room.free)), 0, 0) for _ in range(s.NB)]
            for _ in range(ep_len):
                a = int(s.rng.integers(NA)); b2 = s.step_all(balls, a)
                X.append((balls, a, b2)); balls = b2
        return X[:n]


def view(room, p):
    x, y = divmod(p, room.n)
    return [float(room.blocked(x + dx, y + dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]


def outcome(room, p, vx, vy, p2, vx2, vy2):
    (x, y), (x2, y2) = divmod(p, room.n), divmod(p2, room.n)
    return [int(np.clip(x2 - x, -1, 1)) + 1, int(np.clip(y2 - y, -1, 1)) + 1, vx2 + 1, vy2 + 1]


def encode(room, X, G):
    OFF = np.concatenate([[0], np.cumsum(G)]); NB = (len(G) - 1) // 6
    W = np.zeros((len(X), 9 * NB)); V = np.zeros((len(X), OFF[-1]))
    for i, (balls, a, b2) in enumerate(X):
        V[i, a] = 1
        for b, ((p, vx, vy), (p2, vx2, vy2)) in enumerate(zip(balls, b2)):
            W[i, 9 * b:9 * b + 9] = view(room, p)
            vals = [vx + 1, vy + 1] + outcome(room, p, vx, vy, p2, vx2, vy2)
            for k, v in enumerate(vals): V[i, OFF[1 + 6 * b + k] + v] = 1
    return W, V


class AnyNet:
    """周りを押さえ、組の0/1と隠れ h（0/1）を揺らすボルツマンのネットワーク（組どうしの横の結合つき）。どの組でも押さえられる。"""
    def __init__(s, G, nw, H, rng, neg='data', mf_train=20):
        s.G, s.rng, s.H, s.neg, s.mf_train = G, rng, H, neg, mf_train; s.OFF = np.concatenate([[0], np.cumsum(G)]); s.NG = len(G); nv = int(s.OFF[-1])
        s.P = dict(Ww=rng.normal(0, .01, (nw, H)), Wv=rng.normal(0, .01, (nv, H)), B=np.zeros((nw, nv)),
                   bv=np.zeros(nv), bh=np.zeros(H), L=np.zeros((nv, nv)))
        s.Lmask = np.ones((nv, nv))
        for g in range(s.NG): s.Lmask[s.OFF[g]:s.OFF[g + 1], s.OFF[g]:s.OFF[g + 1]] = 0
        s.M = {k: 0 * v for k, v in s.P.items()}; s.Vv = {k: 0 * v for k, v in s.P.items()}; s.t = 0

    def sl(s, g): return slice(s.OFF[g], s.OFF[g + 1])

    def sweep(s, V, hc, vb, freeM, beta=1.0):
        """freeM[i,g]=True の組だけ揺らす（行ごとに押さえ方が違ってよい）"""
        P = s.P; h = (s.rng.random((len(V), s.H)) < sig(beta * (hc + V @ P['Wv']))) * 1.
        lg = h @ P['Wv'].T + vb
        for g in s.rng.permutation(s.NG):
            rows = freeM[:, g]
            if not rows.any(): continue
            l = lg[rows, s.sl(g)] + V[rows] @ P['L'][:, s.sl(g)]
            p = softmax(beta * l); u = s.rng.random((len(p), 1))
            idx = (u > p.cumsum(1)).sum(1).clip(max=s.G[g] - 1)
            blk = V[:, s.sl(g)]; blk[rows] = np.eye(s.G[g])[idx]; V[:, s.sl(g)] = blk
        return h

    def mf_start(s, W, V, freeM, iters):
        """揺らす組を「どれも同じ割合（真ん中）」から始め、割合（中間の値）のまま整えてから、一番大きい値で始める"""
        P = s.P; hc = W @ P['Ww'] + P['bh']; vb = W @ P['B'] + P['bv']; V = V.copy()
        for g in range(s.NG):
            blk = V[:, s.sl(g)]; blk[freeM[:, g]] = 1.0 / s.G[g]; V[:, s.sl(g)] = blk
        for _ in range(iters):
            lg = sig(hc + V @ P['Wv']) @ P['Wv'].T + vb
            for g in range(s.NG):
                rows = freeM[:, g]
                if not rows.any(): continue
                blk = V[:, s.sl(g)]; q = softmax(lg[rows, s.sl(g)] + V[rows] @ P['L'][:, s.sl(g)])
                blk[rows] = 0.5 * blk[rows] + 0.5 * q; V[:, s.sl(g)] = blk
        for g in range(s.NG):
            blk = V[:, s.sl(g)]; r = freeM[:, g]; blk[r] = np.eye(s.G[g])[blk[r].argmax(1)]; V[:, s.sl(g)] = blk
        return V

    def grad(s, W, V0, freeM, K):
        """押さえた時（データ）− 揺らした時（K回の時間平均）"""
        P = s.P; m = len(V0); hc = W @ P['Ww'] + P['bh']; vb = W @ P['B'] + P['bv']
        ph0 = sig(hc + V0 @ P['Wv']); V = V0.copy(); EV = 0; Eh = 0; EVh = 0; EVV = 0
        if s.neg == 'mf':   # 学ぶ時も答える時と同じく、真ん中（割合）から整えた所から揺らす
            V = s.mf_start(W, V0, freeM, s.mf_train)
        for _ in range(K):
            s.sweep(V, hc, vb, freeM); ph = sig(hc + V @ P['Wv'])
            EV = EV + V / K; Eh = Eh + ph / K; EVh = EVh + V.T @ ph / (K * m); EVV = EVV + V.T @ V / (K * m)
        d = (V0.T @ V0 / m - EVV) * s.Lmask
        return dict(Ww=W.T @ (ph0 - Eh) / m, Wv=V0.T @ ph0 / m - EVh, B=W.T @ (V0 - EV) / m,
                    bv=(V0 - EV).mean(0), bh=(ph0 - Eh).mean(0), L=(d + d.T) / 2)

    def grad_pl(s, W, V0):
        """1つの組だけを外し、残りは全部押さえて、外した組の取りうる値を全部確かめて学ぶ（擬似尤度、Besag 1975）。
        外した組については揺らし続けた極限（K=0）と同じ。組を1つずつ全部外して足し合わせる。"""
        P = s.P; m = len(V0); hc = W @ P['Ww'] + P['bh']; vb = W @ P['B'] + P['bv']
        A0 = hc + V0 @ P['Wv']; ph0 = sig(A0)
        g = {k: 0 * v for k, v in P.items()}
        for gi in range(s.NG):
            sl = s.sl(gi); n = s.G[gi]; Vb = V0.copy(); Vb[:, sl] = 0
            Ab = hc + Vb @ P['Wv']; Lb = Vb @ P['L'][:, sl]   # この組を0にした時（ほかの組からの寄与）
            # 値 j のときの -自由エネルギー：vb_j + L寄与_j + Σ softplus(Ab + Wv_j)
            Wj = P['Wv'][sl]; F = vb[:, sl] + Lb + np.stack([np.logaddexp(0, Ab + Wj[j]).sum(1) for j in range(n)], 1)
            p = softmax(F); Ph = np.stack([sig(Ab + Wj[j]) for j in range(n)], 1)   # m×n×H
            Eh = np.einsum('mj,mjh->mh', p, Ph); EV = Vb.copy(); EV[:, sl] = p
            g['Ww'] += W.T @ (ph0 - Eh) / m; g['B'][:, sl] += W.T @ (V0[:, sl] - p) / m
            g['bv'][sl] += (V0[:, sl] - p).mean(0); g['bh'] += (ph0 - Eh).mean(0)
            # Wv：外した組の行は値ごとの期待、ほかの組の行は押さえたまま h の期待だけが変わる
            g['Wv'] += (V0.T @ ph0 - Vb.T @ Eh) / m; g['Wv'][sl] -= np.einsum('mj,mjh->jh', p, Ph) / m
            g['Wv'][sl] -= 0  # （V0 の sl 部分は上の V0.T @ ph0 に入っている）
            d = np.zeros_like(P['L']); d[:, sl] = Vb.T @ (V0[:, sl] - p) / m; d = d * s.Lmask
            g['L'] += (d + d.T) / 2
        return {k: v / s.NG for k, v in g.items()}

    def step(s, g, lr):
        s.t += 1
        for k in s.P:
            s.M[k] = .9 * s.M[k] + .1 * g[k]; s.Vv[k] = .999 * s.Vv[k] + .001 * g[k] ** 2
            s.P[k] += lr * (s.M[k] / (1 - .9 ** s.t)) / (np.sqrt(s.Vv[k] / (1 - .999 ** s.t)) + 1e-8)

    def energy(s, V, h, hc, vb):
        P = s.P
        return -((V * vb).sum(1) + (h * hc).sum(1) + ((V @ P['Wv']) * h).sum(1) + 0.5 * np.einsum('ij,jk,ik->i', V, P['L'], V))

    def sample_pt(s, W, V0, freeM, cfg, targets):
        """温度の入れ替えつきで揺らし、targets の組の値の組み合わせが何割だったかを数える（行ごとの辞書）"""
        betas = [float(b) for b in cfg['betas'].split(',')]; P = s.P; m = len(W)
        hc = W @ P['Ww'] + P['bh']; vb = W @ P['B'] + P['bv']
        Vs = [s.mf_start(W, V0, freeM, cfg['mf_iters']) for _ in betas]
        counts = [dict() for _ in range(m)]; n = 0
        for t in range(cfg['sweeps']):
            Es = []
            for k, b in enumerate(betas):
                s.sweep(Vs[k], hc, vb, freeM, b)
                h = (s.rng.random((m, s.H)) < sig(b * (hc + Vs[k] @ P['Wv']))) * 1.
                Es.append(s.energy(Vs[k], h, hc, vb))
            for k in range(len(betas) - 1):
                sw = s.rng.random(m) < np.minimum(1, np.exp((betas[k] - betas[k + 1]) * (Es[k] - Es[k + 1])))
                tmp = Vs[k][sw].copy(); Vs[k][sw] = Vs[k + 1][sw]; Vs[k + 1][sw] = tmp
                te = Es[k][sw].copy(); Es[k][sw] = Es[k + 1][sw]; Es[k + 1][sw] = te
            if t >= cfg['burn']:
                vals = np.stack([Vs[0][:, s.sl(g)].argmax(1) for g in targets], 1)
                for i in range(m):
                    key = tuple(vals[i]); counts[i][key] = counts[i].get(key, 0) + 1
                n += 1
        return [{k: v / n for k, v in c.items()} for c in counts]


class MaskMLP:
    """1つの普通のAI：周り＋押さえた組（揺らす所は0）＋押さえた印 → 各組の割合。
    同じネットワークを2通りに使う：組ごとの割合の積（product）と、1組ずつ聞いて押さえていく形（chain、順番を問わないNADEの使い方）。"""
    def __init__(s, G, nw, H, rng):
        s.G = G; s.OFF = np.concatenate([[0], np.cumsum(G)]); s.NG = len(G); nv = int(s.OFF[-1]); nin = nw + nv + s.NG
        s.P = dict(W1=rng.normal(0, np.sqrt(2 / nin), (nin, H)), b1=np.zeros(H), W2=rng.normal(0, np.sqrt(1 / H), (H, nv)), b2=np.zeros(nv))
        s.M = {k: 0 * v for k, v in s.P.items()}; s.Vv = {k: 0 * v for k, v in s.P.items()}; s.t = 0

    def inp(s, W, V, freeM):
        X = V.copy()
        for g in range(s.NG):
            blk = X[:, s.OFF[g]:s.OFF[g + 1]]; blk[freeM[:, g]] = 0; X[:, s.OFF[g]:s.OFF[g + 1]] = blk
        return np.concatenate([W, X, (~freeM).astype(float)], 1)

    def probs(s, W, V, freeM):
        lg = np.maximum(s.inp(W, V, freeM) @ s.P['W1'] + s.P['b1'], 0) @ s.P['W2'] + s.P['b2']
        return [softmax(lg[:, s.OFF[g]:s.OFF[g + 1]]) for g in range(s.NG)]

    def fit_batch(s, W, V, freeM, lr=1e-3):
        P = s.P; X = s.inp(W, V, freeM); h = np.maximum(X @ P['W1'] + P['b1'], 0); lg = h @ P['W2'] + P['b2']; d = np.zeros_like(lg)
        for g in range(s.NG):
            sl = slice(s.OFF[g], s.OFF[g + 1]); d[:, sl] = freeM[:, g:g + 1] * (V[:, sl] - softmax(lg[:, sl]))
        d /= len(X); dh = (d @ P['W2'].T) * (h > 0); g_ = dict(W1=X.T @ dh, b1=dh.sum(0), W2=h.T @ d, b2=d.sum(0)); s.t += 1
        for k in P:
            s.M[k] = .9 * s.M[k] + .1 * g_[k]; s.Vv[k] = .999 * s.Vv[k] + .001 * g_[k] ** 2
            P[k] += lr * (s.M[k] / (1 - .9 ** s.t)) / (np.sqrt(s.Vv[k] / (1 - .999 ** s.t)) + 1e-8)


def random_mask(rng, m, NG, p):
    F = rng.random((m, NG)) >= p
    F[~F.any(1), rng.integers(NG)] = True
    return F


# ---- 評価の問い：今の状態と手は全部押さえ、いくつかの玉の結果も押さえ、残りの玉の結果を一緒に聞く ----
def true_dist(world, balls, a, obs_idx, obs_out, tgt_idx):
    """本物の割合（床の具合と玉ごとの滑りを全部数え上げる）。返すのは tgt の玉の結果の組 → 割合"""
    SL, CA, DAY = world.slip_probs(); room = world.room; res = {}
    outs = []
    for (p, vx, vy) in balls:
        o_push = outcome(room, p, vx, vy, *room.step(p, vx, vy, a)); o_none = outcome(room, p, vx, vy, *room.step(p, vx, vy, 0))
        outs.append((o_push, o_none))
    tot = 0
    for day, pd in [(1, DAY), (0, 1 - DAY)]:
        pf = SL if day else CA
        for slips in itertools.product([0, 1], repeat=len(balls)):
            pr = pd
            for s_ in slips: pr *= (pf if (s_ and a) else (1 - pf) if a else (1.0 if s_ == 0 else 0.0))
            if pr == 0: continue
            o = [outs[b][1] if slips[b] else outs[b][0] for b in range(len(balls))]
            if any(tuple(o[b]) != tuple(obs_out[j]) for j, b in enumerate(obs_idx)): continue
            key = tuple(v for b in tgt_idx for v in o[b]); res[key] = res.get(key, 0) + pr; tot += pr
    return {k: v / tot for k, v in res.items()}


def tv(pred, truth):
    keys = set(pred) | set(truth)
    return 0.5 * sum(abs(pred.get(k, 0) - truth.get(k, 0)) for k in keys)


def main(seed, out, cfg):
    rng = np.random.default_rng(seed); log = lambda *a: print(*a, flush=True)
    G, names = layout(cfg['NB']); NG = len(G); OFF = np.concatenate([[0], np.cumsum(G)])
    Ws, Vs = [], []
    for _ in range(cfg['n_rooms']):
        room = BigRoom(8, rng); w = World(room, cfg, rng); W_, V_ = encode(room, w.rollout(cfg['steps_per_room']), G); Ws.append(W_); Vs.append(V_)
    W = np.concatenate(Ws); V = np.concatenate(Vs); sec = {}
    if cfg['load']:   # 学び直さず、前に学んだネットワークを読み込んで答え方だけ変えて測る
        net = AnyNet(G, W.shape[1], cfg['H'], rng); d = np.load(f"{cfg['load']}/pbit_seed{seed}.npz"); net.P = {k: d[k] for k in d}
        mm = MaskMLP(G, W.shape[1], cfg['mlp_hidden'], rng); d = np.load(f"{cfg['load']}/mlp_seed{seed}.npz"); mm.P = {k: d[k] for k in d}
        return evaluate_all(seed, out, cfg, net, mm, G, {})
    t0 = time.time(); net = AnyNet(G, W.shape[1], cfg['H'], rng, cfg['neg'], cfg['mf_train'])
    for e in range(cfg['epochs']):
        perm = rng.permutation(len(W))
        for i in range(0, len(W), 100):
            b = perm[i:i + 100]
            if cfg['neg'] == 'pl': net.step(net.grad_pl(W[b], V[b]), cfg['lr'])
            else: net.step(net.grad(W[b], V[b], random_mask(rng, len(b), NG, cfg['p_clamp']), cfg['K']), cfg['lr'])
        log(f'  p-bitのネットワーク {e + 1}/{cfg["epochs"]}')
    sec['pbit'] = time.time() - t0
    t0 = time.time(); mm = MaskMLP(G, W.shape[1], cfg['mlp_hidden'], rng)
    for e in range(cfg['mlp_epochs']):
        perm = rng.permutation(len(W))
        for i in range(0, len(W), 100):
            b = perm[i:i + 100]; mm.fit_batch(W[b], V[b], random_mask(rng, len(b), NG, cfg['p_clamp']))
    sec['mlp'] = time.time() - t0
    os.makedirs(out, exist_ok=True); np.savez(f'{out}/pbit_seed{seed}.npz', **net.P); np.savez(f'{out}/mlp_seed{seed}.npz', **mm.P)
    return evaluate_all(seed, out, cfg, net, mm, G, sec)


def evaluate_all(seed, out, cfg, net, mm, G, sec):
    log = lambda *a: print(*a, flush=True); NG = len(G); OFF = np.concatenate([[0], np.cumsum(G)])

    # 評価：初めての部屋。問いの形（押さえる玉の数 0〜NB-1、聞く玉は残り全部）は乱数で選ぶ
    tr = np.random.default_rng(seed + 10 ** 6); rows = []
    for _ in range(cfg['test_rooms']):
        room = BigRoom(8, tr); w = World(room, cfg, tr); X = w.rollout(cfg['test_steps'])
        for (balls, a, b2) in X:
            if a == 0: continue   # 押さない時は滑りが関係ないので問いにしない
            k = int(tr.integers(cfg['NB'])); perm = tr.permutation(cfg['NB']); obs, tgt = sorted(perm[:k]), sorted(perm[k:])
            rows.append((room, w, balls, a, b2, obs, tgt))
    sel = tr.choice(len(rows), min(cfg['n_eval'], len(rows)), replace=False); rows = [rows[i] for i in sel]
    Wt = np.zeros((len(rows), 9 * cfg['NB'])); Vt = np.zeros((len(rows), OFF[-1])); F = np.zeros((len(rows), NG), bool); T = []
    for i, (room, w, balls, a, b2, obs, tgt) in enumerate(rows):
        wi, vi = encode(room, [(balls, a, b2)], G); Wt[i] = wi[0]; Vt[i] = vi[0]
        for b in tgt:
            for k in range(2, 6): F[i, 1 + 6 * b + k] = True
        T.append(true_dist(w, balls, a, obs, [outcome(room, *balls[b], *b2[b]) for b in obs], tgt))
    log(f'  問い {len(rows)} 個')
    res = dict(seed=seed, cfg=cfg, sec=sec, by_k={})
    # p-bit：聞く玉の数ごとにまとめて揺らす（targets の並びが同じ行どうし）
    pred = {'pbit': [None] * len(rows), 'mlp_product': [None] * len(rows), 'mlp_chain': [None] * len(rows)}
    groups = {}
    for i, r in enumerate(rows): groups.setdefault(tuple(r[6]), []).append(i)
    for tgt, idx in groups.items():
        idx = np.array(idx); targets = [1 + 6 * b + k for b in tgt for k in range(2, 6)]
        P_ = net.sample_pt(Wt[idx], Vt[idx], F[idx], cfg, targets)
        for j, i in enumerate(idx): pred['pbit'][i] = P_[j]
        # 普通のAI：本物の答えの候補（本物で起こりうる組）と、それ以外にどれだけ割合を置いたかで比べる
        for j, i in enumerate(idx):
            cand = list(T[i].keys())
            # product
            ps = mm.probs(Wt[i:i + 1], Vt[i:i + 1], F[i:i + 1])
            pr = {c: float(np.prod([ps[g][0, v] for g, v in zip(targets, c)])) for c in cand}
            pr['other'] = max(0.0, 1 - sum(pr.values())); pred['mlp_product'][i] = pr   # 本物で起こらない組に置いた割合
            # chain：1組ずつ、前の組を押さえてから次を聞く
            pc = {}
            for c in cand:
                Vc = Vt[i:i + 1].copy(); Fc = F[i:i + 1].copy(); p = 1.0
                for g, v in zip(targets, c):
                    p *= float(mm.probs(Wt[i:i + 1], Vc, Fc)[g][0, v])
                    Vc[0, OFF[g]:OFF[g + 1]] = np.eye(G[g])[v]; Fc[0, g] = False
                pc[c] = p
            pc['other'] = max(0.0, 1 - sum(pc.values())); pred['mlp_chain'][i] = pc
    for name, P_ in pred.items():
        for i, r in enumerate(rows):
            k = len(r[5]); d = res['by_k'].setdefault(str(k), {}).setdefault(name, [])
            d.append(tv(P_[i], T[i]))
    summ = {k: {n: float(np.mean(v)) for n, v in d.items()} for k, d in res['by_k'].items()}
    res['summary'] = summ; res['n'] = {k: len(next(iter(d.values()))) for k, d in res['by_k'].items()}
    log('ずれ（押さえた玉の数ごと）', json.dumps(summ, ensure_ascii=False), res['n'], sec)
    os.makedirs(out, exist_ok=True); json.dump(res, open(f'{out}/seed{seed}.json', 'w'), ensure_ascii=False)
    return res


if __name__ == '__main__':
    cfg = dict(CFG)
    for a in sys.argv[3:]:
        k, v = a.split('='); cfg[k] = type(CFG[k])(v)
    main(int(sys.argv[1]), sys.argv[2], cfg)
