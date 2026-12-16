# 査読を受けた追加の本番（12-03）：公平な比べ相手と、計画の比べ相手を足す。
# 学ぶデータ・p-bitのつながり（K=0）・普通のAI（1つのネットワーク）は big_chain2.py と全く同じ（同じ乱数の順）。その後に足す：
#   mlpchain : 普通のAIも「つないで1組ずつ答える」形。順番は p-bit 側と同じやり方（取っておいた2割で一番当たる組から）で自分で選ぶ。
#   mlp81    : 普通のAIで 81通り（4組の組み合わせ）を一度に選ぶ形。
#   bfs_*    : 計画の比べ相手。覚えた表の「一番ありそうな行き先」だけを使う普通の最短経路探し（BFS）。予想と違えば同じく書き換えて探し直す。
# どの方法も、成功・手数・最短手数（本物の表でのBFS）を記録する。
import sys, os, json, time, itertools, numpy as np
from collections import deque
from e22_core import NA, softmax
from local_rbm import YG, NY
from big import BigRoom, run_wet
from chain import Chain, Adam

seed, n, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
CFG = dict(n_rooms=4, steps_per_room=20000, H=64, epochs=20, lr=0.003, K=0, val_frac=0.2, table_sweeps=200, table_burn=20,
           mlp_hidden=128, mlp_epochs=30, mlpchain_hidden=64, mlp81_hidden=128, wet_K=32, n_iter=3 * n + 1, max_steps=4 * n,
           n_pairs=100 if n <= 16 else 50)
rng = np.random.default_rng(seed); Cs, Ys = [], []
for _ in range(CFG['n_rooms']):
    small = BigRoom(8, rng); S, A, S2 = small.random_data(rng, CFG['steps_per_room']); Cs.append(small.cond(S, A)); Ys.append(small.y(S, S2))
C = np.concatenate(Cs); Y = np.concatenate(Ys)
SEC = {}
t0 = time.time(); ch = Chain(C.shape[1], CFG['H'], rng, CFG['epochs'], CFG['lr'], CFG['K'], CFG['val_frac'], log=lambda *a: None).fit(C, Y); SEC['chain'] = time.time() - t0


def train_mlp(X, T, groups, H, epochs, rng):
    """1層の普通のAI（ReLU、Adam 1e-3、100件ずつ）。groups ごとに softmax。"""
    Q = dict(W1=rng.normal(0, np.sqrt(2 / X.shape[1]), (X.shape[1], H)), b1=np.zeros(H), W2=rng.normal(0, np.sqrt(1 / H), (H, T.shape[1])), b2=np.zeros(T.shape[1])); oq = Adam(Q)
    def g(x, y):
        h = np.maximum(x @ Q['W1'] + Q['b1'], 0); lg = h @ Q['W2'] + Q['b2']; d = np.zeros_like(lg)
        for a, b in groups: d[:, a:b] = y[:, a:b] - softmax(lg[:, a:b])
        d /= len(x); dh = (d @ Q['W2'].T) * (h > 0); return dict(W1=x.T @ dh, b1=dh.sum(0), W2=h.T @ d, b2=d.sum(0))
    for e in range(epochs):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), 100): oq.step(g(X[perm[i:i+100]], T[perm[i:i+100]]), 1e-3)
    return Q


def mlp_out(Q, X, groups):
    lg = np.maximum(X @ Q['W1'] + Q['b1'], 0) @ Q['W2'] + Q['b2']
    return np.concatenate([softmax(lg[:, a:b]) for a, b in groups], 1)


def nparams(Q): return int(sum(v.size for v in Q.values()))


t0 = time.time(); Q = train_mlp(C, Y, YG, CFG['mlp_hidden'], CFG['mlp_epochs'], rng); SEC['mlp'] = time.time() - t0   # big_chain2.py と同じ普通のAI

# 普通のAIのつながり：順番は p-bit 側と同じやり方で自分で選ぶ
t0 = time.time(); nv = int(len(C) * CFG['val_frac']); perm = rng.permutation(len(C)); va, tr = perm[:nv], perm[nv:]
G = [Y[:, 3 * g:3 * g + 3] for g in range(4)]; morder, mnets, left = [], [], [0, 1, 2, 3]
while left:
    best = None
    for g in left:
        Xc = np.concatenate([C] + [G[o] for o in morder], 1)
        q = train_mlp(Xc[tr], G[g][tr], [(0, 3)], CFG['mlpchain_hidden'], CFG['mlp_epochs'], rng)
        a = float((mlp_out(q, Xc[va], [(0, 3)]).argmax(1) == G[g][va].argmax(1)).mean())
        if best is None or a > best[0]: best = (a, g, q)
    morder.append(best[1]); mnets.append(best[2]); left.remove(best[1])
SEC['mlpchain'] = time.time() - t0

# 普通のAIで81通りを一度に
t0 = time.time(); Y81 = np.eye(81)[Y[:, 0:3].argmax(1) * 27 + Y[:, 3:6].argmax(1) * 9 + Y[:, 6:9].argmax(1) * 3 + Y[:, 9:12].argmax(1)]
Q81 = train_mlp(C, Y81, [(0, 81)], CFG['mlp81_hidden'], CFG['mlp_epochs'], rng); SEC['mlp81'] = time.time() - t0

PAR = dict(chain=int(sum(net.Wc.size + net.Wy.size + net.B.size + net.by.size + net.bh.size for net in ch.nets)),
           mlp=nparams(Q), mlpchain=int(sum(nparams(q) for q in mnets)), mlp81=nparams(Q81))

# 試す部屋（big_chain2.py と同じ作り方）
big = BigRoom(n, np.random.default_rng(seed * 7919 + n)); Tt = big.true_table()
SS = np.repeat(np.arange(big.NS), NA); AA = np.tile(np.arange(NA), big.NS); Ca = big.cond(SS, AA); Ya = big.y(SS, Tt[SS, AA])
live = np.array([big.sdec(s)[0] in big.free for s in SS])
truth = Ya[:, 0:3].argmax(1) * 27 + Ya[:, 3:6].argmax(1) * 9 + Ya[:, 6:9].argmax(1) * 3 + Ya[:, 9:12].argmax(1)

J = {}
t0 = time.time(); J['chain'] = ch.predict_joint(Ca, CFG['table_sweeps'], CFG['table_burn']); SEC['chain_table'] = time.time() - t0
P = mlp_out(Q, Ca, YG); J['mlp'] = np.einsum('ma,mb,mc,md->mabcd', P[:, 0:3], P[:, 3:6], P[:, 6:9], P[:, 9:12]).reshape(len(Ca), 81)
Jm = np.zeros((len(Ca),) + (3,) * 4); cache = {}
for vals in itertools.product(range(3), repeat=4):   # order の順の答え
    p = np.ones(len(Ca))
    for k, g in enumerate(morder):
        key = (k, vals[:k])
        if key not in cache: cache[key] = mlp_out(mnets[k], np.concatenate([Ca] + [np.eye(3)[[vals[j]] * len(Ca)] for j in range(k)], 1), [(0, 3)])
        p = p * cache[key][:, vals[k]]
    idx = [0] * 4
    for k, g in enumerate(morder): idx[g] = vals[k]
    Jm[(slice(None),) + tuple(idx)] = p
J['mlpchain'] = Jm.reshape(len(Ca), 81)
J['mlp81'] = mlp_out(Q81, Ca, [(0, 81)])
tabs = {k: big.sparse_table_joint(v) for k, v in J.items()}
acc = {k: float((v.argmax(1) == truth)[live].mean()) for k, v in J.items()}


def run_bfs(room, Tt, idx, pr, s0, gp, rng, max_steps, check):
    """覚えた表で一番ありそうな行き先だけを使う最短経路探し（ゴールから逆向きにBFS）"""
    idx = idx.copy(); pr = pr.copy()
    def dist_map():
        nxt = np.take_along_axis(idx, pr.argmax(-1)[..., None], -1)[..., 0]   # (状態, 手)
        rev = [[] for _ in range(room.NS)]
        for s in range(room.NS):
            for a in range(NA): rev[nxt[s, a]].append(s)
        D = np.full(room.NS, np.inf); q = deque()
        for s in range(room.NS):
            if room.sdec(s)[0] == gp: D[s] = 0; q.append(s)
        while q:
            u = q.popleft()
            for v in rev[u]:
                if D[v] == np.inf: D[v] = D[u] + 1; q.append(v)
        return nxt, D
    nxt, D = dist_map(); s = s0
    for k in range(max_steps):
        if room.sdec(s)[0] == gp: return True, k
        dd = D[nxt[s]]; best = np.flatnonzero(dd <= dd.min() + 1e-9); a = int(rng.choice(best)); s2 = Tt[s, a]
        if check and nxt[s, a] != s2:
            idx[s, a] = s2; pr[s, a] = 0; pr[s, a, 0] = 1; nxt, D = dist_map()
        s = s2
    return room.sdec(s)[0] == gp, max_steps


res = dict(seed=seed, n=n, cfg=CFG, order=[int(o) for o in ch.order], mlp_order=[int(o) for o in morder], sec=SEC, params=PAR, all_acc=acc, methods={})
pairs = big.pairs(Tt, np.random.default_rng(seed * 1000 + n), CFG['n_pairs'])
for src in ['chain', 'mlp', 'mlpchain', 'mlp81']:
    for check in [False, True]:
        rows = []
        for s0, gp, L in pairs:
            ok, st = run_wet(big, Tt, *tabs[src], s0, gp, np.random.default_rng(seed * 100000 + s0 * 7 + gp), CFG['wet_K'], CFG['n_iter'], CFG['max_steps'], check)
            rows.append(dict(ok=bool(ok), steps=int(st), L=int(L)))
        res['methods'][f"{'check' if check else 'wet'}_{src}"] = rows
for src in ['chain', 'mlp81']:
    rows = []
    for s0, gp, L in pairs:
        ok, st = run_bfs(big, Tt, *tabs[src], s0, gp, np.random.default_rng(seed * 100000 + s0 * 7 + gp), CFG['max_steps'], True)
        rows.append(dict(ok=bool(ok), steps=int(st), L=int(L)))
    res['methods'][f'bfscheck_{src}'] = rows
os.makedirs(OUT, exist_ok=True); json.dump(res, open(f'{OUT}/seed{seed}_n{n}.json', 'w'), ensure_ascii=False)
print(seed, n, res['order'], res['mlp_order'], {k: round(v, 4) for k, v in acc.items()},
      {k: f"{sum(r['ok'] for r in v)}/{len(v)}" for k, v in res['methods'].items()}, {k: round(v) for k, v in SEC.items()}, flush=True)
