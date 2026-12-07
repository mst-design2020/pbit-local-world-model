# 案A（12-07）：学ぶのは普通のAI、道探しはp-bit。
# 世界：たまに押しが効かない部屋（s4の2段目と同じ SlipRoom、滑る割合 slip）。
# 1) 普通のAI（周り3×3・速さ・手 → 次の「ずれx・ずれy・速さx・速さy」81通りの割合）を、でたらめに押した記録で学ぶ。
# 2) その予想を、状態ごとのp-bit（0/1）どうしの「濡らす強さ」に写す（学び直しはしない）。
# 3) 濡れのp-bit：ゴールを押さえ、各p-bitは「濡れた所へ1歩で行ける確からしさ」で濡れる。写しK個。
#    写しK個の時間平均（何割が k 回目までに濡れたか）＝ k 歩以内に着ける確からしさの見積もり（中間の値）。
# 比べ：普通のAI＋CEM（同じ予想、候補を試す）／普通のAI＋正確な計算（同じ予想で値の繰り返し）／本物の世界＋正確な計算（上限）。
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../followup'))
sys.path.insert(0, os.path.join(HERE, '..'))
from anydir import SlipRoom, make_xy, MLP, query_input, onehot_joint, QUERIES, GROUPS
from e22_core import softmax, NA

FREE = QUERIES['fwd']


def train_nn(cfg, rng):
    W, V = [], []
    for _ in range(cfg['n_rooms']):
        r = SlipRoom(8, rng, cfg['slip']); w, v = make_xy(r, rng, cfg['steps_per_room']); W.append(w); V.append(v)
    W = np.concatenate(W); V = np.concatenate(V)
    X = query_input(W, V, FREE); T = onehot_joint(V, FREE)
    net = MLP(X.shape[1], T.shape[1], cfg['mlp_hidden'], rng); one = np.ones(len(X))
    for e in range(cfg['mlp_epochs']):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), 100):
            b = perm[i:i + 100]; net.fit_batch(X[b], T[b], [(0, T.shape[1], one[b])])
    return net


def nn_table(room, net):
    """普通のAIの予想 → 各（状態・手）の行き先81通りと確からしさ（＝p-bitどうしの濡らす強さ）"""
    S = np.repeat(np.arange(room.NS), NA); A = np.tile(np.arange(NA), room.NS)
    C = room.cond(S, A)                       # 周り9・速さ6・手5
    X = np.concatenate([C[:, :9], C[:, 9:]], 1)   # query_input の並び（周り＋速さx・速さy・手）と同じ
    J = softmax(net.logits(X))
    return room.sparse_table_joint(J)


def true_table(room, slip):
    """本物の世界の行き先（押しが効く／効かないの2通り）"""
    idx = np.zeros((room.NS, NA, 2), int); pr = np.zeros((room.NS, NA, 2))
    for s in range(room.NS):
        p, vx, vy = room.sdec(s)
        for a in range(NA):
            idx[s, a, 0] = room.sid(*super(SlipRoom, room).step(p, vx, vy, a))
            idx[s, a, 1] = room.sid(*super(SlipRoom, room).step(p, vx, vy, 0))
            pr[s, a] = [1 - slip, slip] if a else [1, 0]
    return idx, pr


def goal_mask(room, gp):
    return np.array([room.sdec(s)[0] == gp for s in range(room.NS)])


# ---- 道探し ----
def wet_pbit(room, idx, pr, gp, rng, K, n_iter):
    """濡れのp-bit。戻り：first（写しごとの初めて濡れた回、K×NS）と、数えた手間（p-bitが目を覚ました数）"""
    g = goal_mask(room, gp)
    w = np.repeat(g[None], K, 0).astype(np.float32)
    first = np.where(g, 0, n_iter + 1)[None].repeat(K, 0)
    pr32 = pr.astype(np.float32); flips = 0
    for k in range(1, n_iter + 1):
        p = np.stack([(pr32 * w[c][idx]).sum(-1).max(-1) for c in range(K)])
        new = (rng.random(p.shape) < p) & (w == 0)
        flips += int((w == 0).sum()); first[new] = k; w[new] = 1
        if w.all(): break
    return first, flips


def wet_pbit2(room, idx, pr, gp, rng, K, n_iter):
    """直した濡れのp-bit（12-07）：手は写しの平均（中間の値）で選び、広げるのは各写しの0/1。
    前の版は写しごとに一番良い手を後から選ぶので見積もりが甘くなった（後知恵の甘さ、Yoon ほか 2008 と同じ形）。
    ここでは全部の写しが同じ手を使い、毎回0/1を引き直す（一度濡れたら濡れたまま、をやめる）。
    すると写しの平均は「その手の選び方で k 歩以内に着ける確からしさ」の偏りのない見積もりになる。"""
    g = goal_mask(room, gp)
    w = np.repeat(g[None], K, 0).astype(np.float32)
    R = [w.mean(0)]; pr32 = pr.astype(np.float32); flips = 0; ar = np.arange(room.NS)
    for k in range(1, n_iter + 1):
        avg = R[-1]
        a = (pr32 * avg[idx]).sum(-1).argmax(-1)                  # 各状態の手：平均（中間の値）で決める
        ii = idx[ar, a]; pp = pr32[ar, a]                          # NS×81
        p = np.stack([(pp * w[c][ii]).sum(-1) for c in range(K)])
        w = (rng.random(p.shape) < p).astype(np.float32); w[:, g] = 1
        flips += K * room.NS; R.append(w.mean(0))
    R = np.array(R)
    D = (1 - R[:-1]).sum(0)                                        # 歩数の見積もり（着かない分は上限で切る）
    return R, D, flips


def exact_reach(room, idx, pr, gp, n_iter):
    """同じ表で正確に：k 歩以内に着ける一番高い確からしさ P_k（値の繰り返し）"""
    g = goal_mask(room, gp); P = g.astype(float); out = [P.copy()]
    for k in range(n_iter):
        P = np.where(g, 1.0, (pr * P[idx]).sum(-1).max(-1)); out.append(P.copy())
    return np.array(out)


def exact_steps(room, idx, pr, gp, n_iter):
    """同じ表で正確に：着くまでの歩数の見積もり（期待値、値の繰り返し）"""
    g = goal_mask(room, gp); Dv = np.where(g, 0.0, n_iter + 1.0)
    for _ in range(n_iter):
        Dv = np.where(g, 0.0, np.minimum(n_iter + 1.0, 1 + (pr * Dv[idx]).sum(-1).min(-1)))
    return Dv


def dense(room, idx, pr):
    M = np.zeros((NA, room.NS, room.NS), np.float32)
    for a in range(NA):
        np.add.at(M[a], (np.repeat(np.arange(room.NS), idx.shape[-1]), idx[:, a].ravel()), pr[:, a].ravel())
    return M


def plan_cem(M, g, s0, T, rng, n_cand, iters, n_elite, alpha=0.7):
    """候補の手の並びを試して良いものに寄せる（12-02と同じ点数：途中でゴールにいる確からしさの一番高い値）"""
    NS = M.shape[1]; P = np.full((T, NA), 1 / NA); gm = g.astype(np.float32)
    for _ in range(iters):
        acts = (rng.random((n_cand, T, 1)) > P.cumsum(1)[None]).sum(-1).clip(max=NA - 1)
        dist = np.zeros((n_cand, NS), np.float32); dist[:, s0] = 1; score = np.zeros(n_cand)
        for k in range(T):
            nd = np.zeros_like(dist)
            for a in range(NA):
                m = acts[:, k] == a
                if m.any(): nd[m] = dist[m] @ M[a]
            dist = nd; score = np.maximum(score, dist @ gm)
        elite = acts[np.argsort(-score)[:n_elite]]
        newP = np.stack([np.bincount(elite[:, k], minlength=NA) / n_elite for k in range(T)])
        P = alpha * newP + (1 - alpha) * P
    return int(P[0].argmax()), n_cand * iters * T


def greedy(idx, pr, Dv, s, rng, tie=None):
    q = (pr[s] * Dv[idx[s]]).sum(-1); best = np.flatnonzero(q <= q.min() + 1e-9)
    if tie is not None and len(best) > 1:      # 同点なら歩数の見積もりで決める
        qt = (pr[s][best] * tie[idx[s][best]]).sum(-1); best = best[qt <= qt.min() + 1e-9]
    return int(rng.choice(best))


def run(room, tidx, tpr, s0, gp, policy, max_steps, rng):
    s = s0
    for k in range(max_steps):
        if room.sdec(s)[0] == gp: return True, k
        a = policy(s, max_steps - k); j = 0 if rng.random() < tpr[s, a, 0] else 1; s = tidx[s, a, j]
    return room.sdec(s)[0] == gp, max_steps


def eval_room(room_seed, net, cfg, n):
    rng = np.random.default_rng(room_seed)
    room = SlipRoom(n, rng, cfg['slip'])
    idx, pr = nn_table(room, net); tidx, tpr = true_table(room, cfg['slip'])
    Tdet = tidx[:, :, 0]
    pairs = room.pairs(Tdet, rng, cfg['n_pairs'])
    M = dense(room, idx, pr) if cfg['cem'] else None
    H = cfg['n_iter']; out = {k: [] for k in ['wet2', 'wet', 'wet_reachp', 'nn_exact', 'nn_exact_reachp', 'true_exact', 'cem', 'shortest']}
    cost = {'wet': [], 'cem': []}; calib = []
    for (s0, gp, L) in pairs:
        ms = int(L) + cfg['slack'] if cfg['slack'] >= 0 else cfg['max_steps']   # 締め切り：滑らない時の最短＋ゆとり
        first, flips = wet_pbit(room, idx, pr, gp, rng, cfg['K'], H)
        Dw = first.mean(0).astype(float)                          # 着くまでの回数の見積もり（写しの平均）
        Pw = np.array([(first <= k).mean(0) for k in range(H + 1)])  # k 回以内に濡れた割合（中間の値）
        Pn = exact_reach(room, idx, pr, gp, H); Dn = exact_steps(room, idx, pr, gp, H)
        Pt = exact_reach(room, tidx, tpr, gp, H); Dt = exact_steps(room, tidx, tpr, gp, H)
        er = np.random.default_rng(int(rng.integers(1 << 30)))    # 同じ問題は同じ滑り方（どの方法も同じ乱数の並び）
        seeds = er.integers(1 << 30, size=cfg['n_runs'])
        def go(pol):
            return [run(room, tidx, tpr, s0, gp, pol, ms, np.random.default_rng(int(sd))) for sd in seeds]
        r_w = go(lambda s, left: greedy(idx, pr, Dw, s, rng))
        r_n = go(lambda s, left: greedy(idx, pr, Dn, s, rng))
        r_t = go(lambda s, left: greedy(tidx, tpr, Dt, s, rng))
        def by_reach(P, D):        # 残りの歩数のうちに着ける確からしさが一番高い手（同点は歩数の見積もり）
            return lambda s, left: greedy(idx, pr, -P[min(H, left - 1)], s, rng, tie=D)
        r_wr = go(by_reach(Pw, Dw)); r_nr = go(by_reach(Pn, Dn))
        R2, D2, fl2 = wet_pbit2(room, idx, pr, gp, rng, cfg['K'], H)
        r_w2 = go(lambda s, left: greedy(idx, pr, -R2[min(H, left - 1)], s, rng, tie=D2))
        out['wet2'] += r_w2
        out['wet'] += r_w; out['nn_exact'] += r_n; out['true_exact'] += r_t
        out['wet_reachp'] += r_wr; out['nn_exact_reachp'] += r_nr
        cost['wet'].append(flips)
        if cfg['cem']:
            g = goal_mask(room, gp); c0 = [0]
            def pc(s, left):
                a, c = plan_cem(M, g, s, cfg['cem_T'], rng, cfg['cem_cand'], cfg['cem_iters'], cfg['cem_elite']); c0[0] += c; return a
            r_c = go(pc); out['cem'] += r_c; cost['cem'].append(c0[0] / max(1, sum(k for _, k in r_c)))
        # 見積もり（始めの所で max_steps 以内に着ける確からしさ）と、実際に着いた割合
        calib.append(dict(L=int(L), p_wet2=float(R2[min(H, ms), s0]), got_wet2=float(np.mean([a for a, _ in r_w2])), p_wet=float(Pw[min(H, ms), s0]), p_nn=float(Pn[min(H, ms), s0]),
                          p_true=float(Pt[min(H, ms), s0]), got_wet=float(np.mean([a for a, _ in r_w])),
                          got_true=float(np.mean([a for a, _ in r_t]))))
    summ = {k: dict(succ=float(np.mean([a for a, _ in v])), steps=float(np.mean([b for a, b in v if a])) if any(a for a, _ in v) else None)
            for k, v in out.items() if v}
    summ['cost_wet_flips_per_problem'] = float(np.mean(cost['wet']))
    if cost['cem']: summ['cost_cem_pairs_per_step'] = float(np.mean(cost['cem']))
    return summ, calib


CFG = dict(slip=0.25, n_rooms=4, steps_per_room=20000, mlp_hidden=128, mlp_epochs=30,
           K=32, n_iter=40, max_steps=20, slack=-1, n_pairs=50, n_runs=10,
           cem=1, cem_T=10, cem_cand=200, cem_iters=6, cem_elite=20)

if __name__ == '__main__':
    seed = int(sys.argv[1]); outd = sys.argv[2]; rooms = [int(x) for x in sys.argv[3].split(',')]; n = int(sys.argv[4])
    cfg = dict(CFG)
    for a in sys.argv[5:]:
        k, v = a.split('='); cfg[k] = type(CFG[k])(v)
    os.makedirs(outd, exist_ok=True)
    rng = np.random.default_rng(seed); t0 = time.time()
    net = train_nn(cfg, rng); print('nn trained', round(time.time() - t0), 's', flush=True)
    np.savez(f'{outd}/nn_seed{seed}.npz', **net.P)
    for rs in rooms:
        t0 = time.time(); summ, calib = eval_room(10 ** 6 + rs, net, cfg, n)
        print(rs, n, json.dumps(summ), round(time.time() - t0), 's', flush=True)
        json.dump(dict(cfg=cfg, room=rs, n=n, summ=summ, calib=calib), open(f'{outd}/room{rs}_n{n}.json', 'w'), indent=1)
