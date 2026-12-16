# 案A-2（12-07）：玉2個・一緒に滑る・風の世界。学ぶのは普通のAI（1組ずつ聞く形）、道探しはp-bit。
# 世界（問いの定義、数は手で決めたもの）：n×nの部屋に玉2個、同じ手が両方にかかる、玉どうしはぶつからない。
#   床：DAY の割合で「よく滑る日」（押しが SLICK の割合で効かない）、普段は CALM。
#   風：WIND の割合で上下左右どれか1つの向きの風が部屋全体に吹き、各玉は HIT の割合でその向きに1マス流される（壁なら流されない）。
# 普通のAI：玉1の次（ずれ−2〜2・次の速さ＝225通り）、玉1の結果を見せて玉2の次（225通り）。ネットワークに「玉2個」「床」「風」は書かない。
# p-bit：玉2個の置き方（状態）ごとに0/1のp-bit。各p-bitは毎回、普通のAIの予想から行き先を1つ引き、そこが濡れていれば濡れる。
#   手は写しの平均（中間の値）を、手ごとに M 回引いて比べて決める（12-07 に直した形：平均で決め、0/1で広げる）。
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../followup'))
sys.path.insert(0, os.path.join(HERE, '..'))
from e22_core import softmax, NA
from big import BigRoom
from anydir import MLP

WD = [(0, 1), (0, -1), (1, 0), (-1, 0)]       # 風の向き（問いの定義）
NO = 225                                       # 玉1個の結果の数：ずれx・ずれy（−2〜2）× 次の速さx・y（−1〜1）


class World:
    def __init__(s, room, cfg):
        s.r, s.c = room, cfg

    def ball(s, p, vx, vy, a, slip, d, hit):
        p2, vx2, vy2 = s.r.step(p, vx, vy, 0 if slip else a)
        if d >= 0 and hit:
            x, y = divmod(p2, s.r.n); nx, ny = x + WD[d][0], y + WD[d][1]
            if not s.r.blocked(nx, ny): p2 = nx * s.r.n + ny
        return p2, vx2, vy2

    def step(s, balls, a, rng):
        pf = s.c['SLICK'] if rng.random() < s.c['DAY'] else s.c['CALM']
        d = int(rng.integers(4)) if rng.random() < s.c['WIND'] else -1
        return [s.ball(p, vx, vy, a, bool(a) and rng.random() < pf, d, rng.random() < s.c['HIT']) for (p, vx, vy) in balls]


def feat(room, p, vx, vy):
    x, y = divmod(p, room.n); f = np.zeros(15)
    f[:9] = [room.blocked(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    f[9 + vx + 1] = 1; f[12 + vy + 1] = 1
    return f


def ocode(room, p, p2, vx2, vy2):
    (x, y), (x2, y2) = divmod(p, room.n), divmod(p2, room.n)
    return (((x2 - x + 2) * 5 + (y2 - y + 2)) * 3 + vx2 + 1) * 3 + vy2 + 1


def odec(o):
    r, vy = divmod(o, 3); r, vx = divmod(r, 3); dx, dy = divmod(r, 5)
    return dx - 2, dy - 2, vx - 1, vy - 1


def make_data(cfg, rng):
    X1, Y1, X2, Y2 = [], [], [], []
    for _ in range(cfg['n_rooms']):
        room = BigRoom(cfg['train_n'], rng); w = World(room, cfg); n = 0
        while n < cfg['steps_per_room']:
            balls = [(int(rng.choice(room.free)), 0, 0) for _ in range(2)]
            for _ in range(50):
                a = int(rng.integers(NA)); b2 = w.step(balls, a, rng); ea = np.eye(NA)[a]
                f1, f2 = feat(room, *balls[0]), feat(room, *balls[1])
                o1 = ocode(room, balls[0][0], *b2[0]); o2 = ocode(room, balls[1][0], *b2[1])
                X1.append(np.concatenate([f1, ea])); Y1.append(o1)
                X2.append(np.concatenate([f2, ea, f1, np.eye(NO)[o1]])); Y2.append(o2)
                balls = b2; n += 1
    return np.array(X1), np.array(Y1), np.array(X2), np.array(Y2)


def fit(X, Y, cfg, rng):
    net = MLP(X.shape[1], NO, cfg['mlp_hidden'], rng); T = np.eye(NO)[Y]; one = np.ones(len(X))
    for e in range(cfg['mlp_epochs']):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), 100):
            b = perm[i:i + 100]; net.fit_batch(X[b], T[b], [(0, NO, one[b])])
    return net


class Space:
    """玉1個の状態（空いたマス×速さ9）と、玉2個の状態（その組）"""
    def __init__(s, room):
        s.r = room; s.F = list(room.free); s.nf = len(s.F); s.S1 = s.nf * 9; s.NJ = s.S1 ** 2
        s.pos = np.repeat(s.F, 9); s.vx = np.tile(np.repeat([-1, 0, 1], 3), s.nf); s.vy = np.tile([-1, 0, 1], 3 * s.nf)
        s.cell = {p: i for i, p in enumerate(s.F)}
        s.f = np.array([feat(room, p, vx, vy) for p, vx, vy in zip(s.pos, s.vx, s.vy)])
        _, s.cid = np.unique(s.f, axis=0, return_inverse=True); s.U = s.cid.max() + 1
        # 結果 o → 次の状態（部屋の外・障害物なら −1）
        s.J = -np.ones((s.S1, NO), int)
        for i in range(s.S1):
            x, y = divmod(int(s.pos[i]), room.n)
            for o in range(NO):
                dx, dy, vx2, vy2 = odec(o); p2 = (x + dx) * room.n + (y + dy)
                if 0 <= x + dx < room.n and 0 <= y + dy < room.n and p2 in s.cell:
                    s.J[i, o] = s.sid(p2, vx2, vy2)

    def sid(s, p, vx, vy): return s.cell[p] * 9 + (vx + 1) * 3 + vy + 1


def nn_tables(sp, net1, net2, cfg):
    """P1[i,a,k]・o1[i,a,k]（玉1、状態ごと、確からしい順に k1max 個）、P2[c2,a,c1,k1,k]・o2（玉2、周りの形ごと）"""
    k1m, k2m = cfg['k1max'], cfg['k2max']; ea = np.eye(NA)
    X = np.concatenate([np.repeat(sp.f, NA, 0), np.tile(ea, (sp.S1, 1))], 1)
    P = softmax(net1.logits(X)).reshape(sp.S1, NA, NO) * (sp.J[:, None, :] >= 0)
    P /= P.sum(-1, keepdims=True)
    o1 = np.argsort(-P, -1)[..., :k1m]; P1 = np.take_along_axis(P, o1, -1)
    lost1 = 1 - P1.sum(-1); P1 /= P1.sum(-1, keepdims=True)
    # 玉2：周りの形 c2 × 手 × 玉1の形 c1 × 玉1の結果（形ごとの上位 k1max）
    fu = np.array([sp.f[sp.cid == c][0] for c in range(sp.U)])
    rep = np.array([np.flatnonzero(sp.cid == c)[0] for c in range(sp.U)])      # 形の代表の状態（玉1の上位の結果を取る）
    o1u = o1[rep]                                                                 # U × NA × k1m
    P2 = np.zeros((sp.U, NA, sp.U, k1m, k2m), np.float32); O2 = np.zeros((sp.U, NA, sp.U, k1m, k2m), np.int16)
    for c2 in range(sp.U):
        rows = []
        for a in range(NA):
            for c1 in range(sp.U):
                for k in range(k1m):
                    rows.append(np.concatenate([fu[c2], ea[a], fu[c1], np.eye(NO)[o1u[c1, a, k]]]))
        Q = softmax(net2.logits(np.array(rows))).reshape(NA, sp.U, k1m, NO)
        oo = np.argsort(-Q, -1)[..., :k2m]; O2[c2] = oo; P2[c2] = np.take_along_axis(Q, oo, -1)
    # 玉1の結果は状態ごとの上位なので、形の代表と違う場合に備え、状態ごとに k1 → 形の代表の k1 の対応を作る
    return dict(P1=P1, o1=o1, P2=P2, O2=O2, o1u=o1u, lost1=float(lost1.mean()))


def joint_kernel(sp, T, a, keep=None):
    """手 a の時の、玉2個の行き先（項）の一覧を作る：戻り idx (NJ×L)、pr (NJ×L)。keep：合計がこの割合に届くまでの項だけ（普通の工夫）"""
    P1, o1, P2, O2, o1u = T['P1'], T['o1'], T['P2'], T['O2'], T['o1u']
    S1 = sp.S1; k1m = P1.shape[-1]; k2m = P2.shape[-1]
    i1 = np.repeat(np.arange(S1), S1); i2 = np.tile(np.arange(S1), S1)
    c1, c2 = sp.cid[i1], sp.cid[i2]
    # 状態ごとの玉1の結果が、形の代表の何番目かを探す（同じ形なら同じ予想なので一致する。外・障害物で落ちた分は形の上位に含まれる）
    idx = np.zeros((sp.NJ, k1m, k2m), np.int64); pr = np.zeros((sp.NJ, k1m, k2m), np.float32)
    for k in range(k1m):
        oo1 = o1[i1, a, k]; j1 = sp.J[i1, oo1]
        kk = (o1u[c1, a] == oo1[:, None]).argmax(-1)                                # 形の代表での順番
        p2 = P2[c2, a, c1, kk]; oo2 = O2[c2, a, c1, kk].astype(int)
        j2 = sp.J[i2[:, None], oo2]; ok = (j2 >= 0) & (j1[:, None] >= 0)
        p2 = p2 * ok; z = p2.sum(-1, keepdims=True); p2 = np.where(z > 0, p2 / np.maximum(z, 1e-12), 0)
        pr[:, k] = P1[i1, a, k][:, None] * p2
        idx[:, k] = np.where(ok, j1[:, None] * S1 + np.maximum(j2, 0), 0)
    idx = idx.reshape(sp.NJ, -1); pr = pr.reshape(sp.NJ, -1)
    pr /= np.maximum(pr.sum(-1, keepdims=True), 1e-12)
    if keep is not None:
        o = np.argsort(-pr, -1); ps = np.take_along_axis(pr, o, -1); cs = np.cumsum(ps, -1)
        m = (cs - ps) < keep; ps = ps * m; idx = np.take_along_axis(idx, o, -1); pr = ps / ps.sum(-1, keepdims=True)
    return idx, pr


def true_kernel(sp, cfg, a):
    """本物の世界の行き先（床2×風5×玉ごとの滑り2・流され2）"""
    room = sp.r; w = World(room, cfg)
    N1 = np.zeros((sp.S1, 2, 5, 2), int)       # 滑り、風（0〜3、4＝なし）、流され
    for i in range(sp.S1):
        for sl in range(2):
            for d in range(5):
                for h in range(2):
                    p2, vx2, vy2 = w.ball(int(sp.pos[i]), int(sp.vx[i]), int(sp.vy[i]), a, sl, d if d < 4 else -1, h)
                    N1[i, sl, d, h] = sp.sid(p2, vx2, vy2)
    i1 = np.repeat(np.arange(sp.S1), sp.S1); i2 = np.tile(np.arange(sp.S1), sp.S1)
    idx, pr = [], []
    for day, pday in ((cfg['SLICK'], cfg['DAY']), (cfg['CALM'], 1 - cfg['DAY'])):
        ps = day if a else 0.0
        for d in range(5):
            pd = cfg['WIND'] / 4 if d < 4 else 1 - cfg['WIND']; ph = cfg['HIT'] if d < 4 else 0.0
            for s1 in range(2):
                for h1 in range(2):
                    for s2 in range(2):
                        for h2 in range(2):
                            p = pday * pd * (ps if s1 else 1 - ps) * (ph if h1 else 1 - ph) * (ps if s2 else 1 - ps) * (ph if h2 else 1 - ph)
                            if p == 0: continue
                            idx.append(N1[i1, s1, d, h1] * sp.S1 + N1[i2, s2, d, h2]); pr.append(np.full(sp.NJ, p))
    return np.stack(idx, 1), np.stack(pr, 1).astype(np.float32)


def goal_mask(sp, g1, g2):
    i1 = np.repeat(np.arange(sp.S1), sp.S1); i2 = np.tile(np.arange(sp.S1), sp.S1)
    return (sp.pos[i1] == g1) & (sp.pos[i2] == g2)


def exact_reach(kern, g, H):
    """正確な計算：k 歩以内に着ける一番高い確からしさ R_k と、その時の手 A_k。項の数も数える"""
    R = [g.astype(np.float32)]; A = [np.zeros(len(g), np.int8)]
    for k in range(H):
        Q = np.stack([(pr * R[-1][idx]).sum(-1) for idx, pr in kern], -1)
        A.append(Q.argmax(-1).astype(np.int8)); R.append(np.where(g, 1, Q.max(-1)).astype(np.float32))
    terms = sum(int((pr > 0).sum()) for _, pr in kern) * H
    return np.array(R), np.array(A), terms


def pbit_reach(kern, g, H, K, M, rng):
    """p-bit：各p-bitは行き先を1つ引くだけ。手は写しの平均を手ごとに M 回引いて比べる。"""
    NJ = len(g); cdf = [np.cumsum(pr, -1) for _, pr in kern]; ar = np.arange(NJ)

    def draw(a_of, n):         # 状態ごとに手 a_of[s] の行き先を n 個引く → NJ×n
        out = np.zeros((NJ, n), np.int64)
        for a in range(len(kern)):
            m = a_of == a
            if not m.any(): continue
            u = rng.random((m.sum(), n)); c = cdf[a][m]
            j = np.minimum((u[:, :, None] > c[:, None, :]).sum(-1), c.shape[1] - 1)
            out[m] = np.take_along_axis(kern[a][0][m], j, -1)
        return out

    w = np.repeat(g[None], K, 0); R = [w.mean(0).astype(np.float32)]; A = [np.zeros(NJ, np.int8)]
    for k in range(H):
        avg = R[-1]
        Q = np.stack([avg[draw(np.full(NJ, a), M)].mean(-1) for a in range(len(kern))], -1)
        a_of = Q.argmax(-1); A.append(a_of.astype(np.int8))
        nxt = draw(a_of, K)                         # NJ×K：写しごとに1つ
        w = w[np.arange(K)[None, :], nxt].T; w[:, g] = True
        R.append(w.mean(0).astype(np.float32))
    terms = NJ * (len(kern) * M + K) * H
    return np.array(R), np.array(A), terms


def bfs(det, s0, g, maxd):
    dist = {s0: 0}; fr = [s0]
    for d in range(1, maxd + 1):
        nf = []
        for s in fr:
            for a in range(det.shape[1]):
                t = int(det[s, a])
                if t not in dist: dist[t] = d; nf.append(t)
                if g[t]: return d
        fr = nf
    return None


def run(sp, cfg, s0, A, H, ms, rng):
    room = sp.r; w = World(room, cfg); S1 = sp.S1
    b = [(int(sp.pos[s0 // S1]), int(sp.vx[s0 // S1]), int(sp.vy[s0 // S1])), (int(sp.pos[s0 % S1]), int(sp.vx[s0 % S1]), int(sp.vy[s0 % S1]))]
    for t in range(ms):
        s = sp.sid(*b[0]) * S1 + sp.sid(*b[1])
        if s in run.goal: return True
        a = int(A[min(H, ms - t)][s]); b = w.step(b, a, rng)
    return (sp.sid(*b[0]) * S1 + sp.sid(*b[1])) in run.goal


def main(seed, outd, rooms, cfg):
    os.makedirs(outd, exist_ok=True); rng = np.random.default_rng(seed); t0 = time.time()
    X1, Y1, X2, Y2 = make_data(cfg, rng)
    net1 = fit(X1, Y1, cfg, rng); net2 = fit(X2, Y2, cfg, rng)
    print('nn', round(time.time() - t0), 's', flush=True)
    for rs in rooms:
        rr = np.random.default_rng(10 ** 6 + rs); t0 = time.time()
        room = BigRoom(cfg['n'], rr); sp = Space(room)
        T = nn_tables(sp, net1, net2, cfg)
        kern = [joint_kernel(sp, T, a) for a in range(NA)]
        kern99 = [joint_kernel(sp, T, a, keep=cfg['keep']) for a in range(NA)]
        tkern = [true_kernel(sp, cfg, a) for a in range(NA)]
        det = np.stack([tk[0][np.arange(sp.NJ), tp.argmax(-1)] for tk, tp in ((t, t[1]) for t in tkern)], 1)
        print(rs, 'NJ', sp.NJ, 'U', sp.U, 'lost1', round(T['lost1'], 4), 'terms/state-action', np.mean([(p > 0).sum(-1).mean() for _, p in kern]).round(1),
              'keep', np.mean([(p > 0).sum(-1).mean() for _, p in kern99]).round(1), round(time.time() - t0), 's', flush=True)
        H = cfg['n_iter']; res = {k: [] for k in ['pbit', 'exact', 'exact99', 'true']}; calib = []; terms = {}
        made = 0; tries = 0
        while made < cfg['n_pairs'] and tries < 1000:
            tries += 1
            c = rr.choice(sp.F, 4); s0 = sp.sid(int(c[0]), 0, 0) * sp.S1 + sp.sid(int(c[1]), 0, 0)
            if c[2] == c[3]: continue
            g = goal_mask(sp, int(c[2]), int(c[3]))
            if g[s0]: continue
            L = bfs(det, s0, g, cfg['max_len'])
            if L is None or L < 3: continue
            made += 1; ms = L + cfg['slack']; run.goal = set(np.flatnonzero(g).tolist())
            t1 = time.time()
            Rp, Ap, terms['pbit'] = pbit_reach(kern, g, H, cfg['K'], cfg['M'], rr)
            Re, Ae, terms['exact'] = exact_reach(kern, g, H)
            R9, A9, terms['exact99'] = exact_reach(kern99, g, H)
            Rt, At, terms['true'] = exact_reach(tkern, g, H)
            seeds = rr.integers(1 << 30, size=cfg['n_runs']); got = {}
            for name, A in (('pbit', Ap), ('exact', Ae), ('exact99', A9), ('true', At)):
                got[name] = [run(sp, cfg, s0, A, H, ms, np.random.default_rng(int(sd))) for sd in seeds]; res[name] += got[name]
            k = min(H, ms)
            calib.append(dict(L=int(L), est_pbit=float(Rp[k][s0]), est_exact=float(Re[k][s0]), est_true=float(Rt[k][s0]),
                              **{f'got_{n}': float(np.mean(v)) for n, v in got.items()}))
            print(' ', made, L, {n: round(float(np.mean(v)), 2) for n, v in got.items()}, 'est', round(float(Rp[k][s0]), 2), round(float(Re[k][s0]), 2), round(time.time() - t1), 's', flush=True)
        summ = {n: float(np.mean(v)) for n, v in res.items()}
        summ.update({f'terms_{n}': v for n, v in terms.items()})
        print(rs, json.dumps(summ), flush=True)
        json.dump(dict(cfg=cfg, room=rs, NJ=sp.NJ, summ=summ, calib=calib), open(f'{outd}/room{rs}.json', 'w'), indent=1)


CFG = dict(DAY=0.3, SLICK=0.8, CALM=0.05, WIND=0.2, HIT=0.5, n=6, train_n=8, n_rooms=4, steps_per_room=20000,
           mlp_hidden=128, mlp_epochs=20, k1max=16, k2max=16, keep=0.99, K=128, M=8, n_iter=16, slack=1,
           n_pairs=30, n_runs=20, max_len=12)

if __name__ == '__main__':
    cfg = dict(CFG)
    for a in sys.argv[4:]:
        k, v = a.split('='); cfg[k] = type(CFG[k])(v)
    main(int(sys.argv[1]), sys.argv[2], [int(x) for x in sys.argv[3].split(',')], cfg)
