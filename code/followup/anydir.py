# 続き 1段目：同じp-bitのネットワークで、前向きにも逆向きにも答えられるか（滑らない迷路の下見）
# ネットワークは「周り3×3（いつも見えている）」を条件に、残りの7つの組（今の速さx・y、手、ずれx・y、次の速さx・y）を
# まとめて覚える。どの組を押さえ、どの組を揺らすかは学ぶたびに乱数で変える（Goodfellow ほか 2013 の
# multi-prediction の考え方を、p-bitのネットワークの「押さえた時−揺らした時」の学びに当てたもの）。
# 問いの3種（問いの定義）：
#   前：今の速さ・手 を押さえ → ずれ・次の速さ（81通り）
#   手：今の速さ・ずれ・次の速さ を押さえ → どの手だったか（5通り）
#   元：手・ずれ・次の速さ を押さえ → 元の速さ（9通り）
# 比べる相手：
#   mlp_each : 問いごとに別々に学んだ普通のAI（問い3つにネットワーク3つ）
#   mlp_mask : 1つの普通のAIに、押さえた所の印を入力して、同じ乱数の押さえ方で学ばせたもの（組ごとの割合しか出せない）
# 正解：別に作った多数の部屋の本物の動きを数えた割合（同じ作り方の部屋・同じでたらめな手）。
import sys, os, json, time, itertools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from e22_core import softmax, sig, NA
from big import BigRoom

GROUPS = [3, 3, NA, 3, 3, 3, 3]                 # 速さx 速さy 手 ずれx ずれy 次の速さx 次の速さy
OFF = np.concatenate([[0], np.cumsum(GROUPS)]); NG = len(GROUPS); NVIS = int(OFF[-1])
QUERIES = {'fwd': [3, 4, 5, 6], 'act': [2], 'back': [0, 1]}   # 揺らす組（それ以外の組は押さえる）


class SlipRoom(BigRoom):
    """たまに押しが効かない部屋（問いの定義）：押した時、slip の割合で手が効かず、今の速さのまま進む。"""
    def __init__(s, n, rng, slip):
        super().__init__(n, rng); s.slip, s.srng = slip, rng

    def step(s, pos, vx, vy, a):
        if a and s.slip > 0 and s.srng.random() < s.slip: a = 0
        return super().step(pos, vx, vy, a)


def make_room(cfg, rng):
    return SlipRoom(8, rng, cfg['slip']) if cfg['slip'] > 0 else BigRoom(8, rng)


def make_xy(room, rng, n):
    S, A, S2 = room.random_data(rng, n)
    C = room.cond(S, A); Y = room.y(S, S2)
    V = np.concatenate([C[:, 9:], Y], 1)          # 組の0/1（速さ・手・ずれ・次の速さ）
    return C[:, :9], V


def codes(V, groups):
    """組の値を1つの番号に（正解の数え上げ用）"""
    out = np.zeros(len(V), int)
    for g in groups:
        out = out * GROUPS[g] + V[:, OFF[g]:OFF[g + 1]].argmax(1)
    return out


def key_of(W, V, clamp):
    k = [W.astype(int) @ (1 << np.arange(9))]
    for g in clamp:
        k.append(V[:, OFF[g]:OFF[g + 1]].argmax(1))
    return list(zip(*k))


class AnyRBM:
    """条件（周り9）を押さえ、組の0/1と隠れ h（0/1）を揺らすボルツマンのネットワーク。どの組でも押さえて残りを揺らせる。"""
    def __init__(s, H, rng, init='data', lateral=False, start='random', slip=0.0):
        s.rng, s.H, s.init, s.start = rng, H, init, start
        s.P = dict(Ww=rng.normal(0, .01, (9, H)), Wv=rng.normal(0, .01, (NVIS, H)), B=np.zeros((9, NVIS)),
                   bv=np.zeros(NVIS), bh=np.zeros(H))
        s.lateral = lateral
        if lateral:   # 組どうしを直接つなぐ横の結合（同じ組の中はつながない、対称）
            s.P['L'] = np.zeros((NVIS, NVIS))
            s.Lmask = np.ones((NVIS, NVIS))
            for g in range(NG): s.Lmask[OFF[g]:OFF[g + 1], OFF[g]:OFF[g + 1]] = 0
        s.M = {k: 0 * v for k, v in s.P.items()}; s.Vv = {k: 0 * v for k, v in s.P.items()}; s.t = 0

    def _sweep(s, V, hc, vb, free, beta=1.0):
        """1回の揺らし：隠れ h をまとめて、次に揺らす組を1つずつ（横の結合があれば今の値を見ながら）"""
        P = s.P; h = (s.rng.random((len(V), s.H)) < sig(beta * (hc + V @ P['Wv']))) * 1.
        lg = h @ P['Wv'].T + vb; ps = {}
        for g in (s.rng.permutation(free) if s.lateral else free):
            a, b = OFF[g], OFF[g + 1]; l = lg[:, a:b] + (V @ P['L'][:, a:b] if s.lateral else 0)
            p = softmax(beta * l); u = s.rng.random((len(p), 1))
            idx = (u > p.cumsum(1)).sum(1).clip(max=GROUPS[g] - 1)
            V[:, a:b] = np.eye(GROUPS[g])[idx]; ps[g] = p
        return h, lg, ps

    def mf_start(s, W, V, free, iters=100):
        """揺らす組を「どれも同じ割合（真ん中）」から始め、0/1の代わりに割合（中間の値）のまま何度か直して、
        一番大きい割合の値から揺らし始める"""
        P = s.P; hc = W @ P['Ww'] + P['bh']; vb = W @ P['B'] + P['bv']; V = V.copy()
        for g in free: V[:, OFF[g]:OFF[g + 1]] = 1.0 / GROUPS[g]
        for _ in range(iters):
            lg = sig(hc + V @ P['Wv']) @ P['Wv'].T + vb
            for g in free:
                a, b = OFF[g], OFF[g + 1]; l = lg[:, a:b] + (V @ P['L'][:, a:b] if s.lateral else 0)
                V[:, a:b] = 0.5 * V[:, a:b] + 0.5 * softmax(l)
        for g in free: V[:, OFF[g]:OFF[g + 1]] = np.eye(GROUPS[g])[V[:, OFF[g]:OFF[g + 1]].argmax(1)]
        return V

    def _sample_groups(s, lg, free):
        out = []
        for g in free:
            p = softmax(lg[:, OFF[g]:OFF[g + 1]]); u = s.rng.random((len(p), 1))
            idx = (u > p.cumsum(1)).sum(1).clip(max=GROUPS[g] - 1)
            out.append((g, np.eye(GROUPS[g])[idx], p))
        return out

    def run(s, W, V, free, sweeps, burn, want_joint=None, anneal=0, b0=1.0, start='random', slip=0.0):
        """押さえた組はそのまま、free の組と h を揺らす。各組の割合（中間の値）と、want_joint の組の同時の割合を返す。"""
        P = s.P; V = V.copy(); hc = W @ P['Ww'] + P['bh']; vb = W @ P['B'] + P['bv']
        if s.start == 'mf': V = s.mf_start(W, V, free)
        else:
            for g in free:   # 揺らす組は乱数から始める（答えを見せない）
                V[:, OFF[g]:OFF[g + 1]] = np.eye(GROUPS[g])[s.rng.integers(GROUPS[g], size=len(V))]
        marg = {g: 0 for g in free}; joint = 0; n = 0
        for t in range(anneal):   # 熱い所（揺れが大きい）から少しずつ冷やして、間違った組み合わせから抜け出しやすくする
            s._sweep(V, hc, vb, free, b0 + (1 - b0) * t / anneal)
        for t in range(sweeps):
            h, lg, pd = s._sweep(V, hc, vb, free)
            if t >= burn:
                for g in free: marg[g] = marg[g] + pd[g]
                if want_joint and not s.lateral:   # h を決めると組どうしは独立なので、割合の積の平均＝同時の割合
                    ps = [softmax(lg[:, OFF[g]:OFF[g + 1]]) for g in want_joint]
                    j = ps[0]
                    for q in ps[1:]: j = (j[:, :, None] * q[:, None, :]).reshape(len(V), -1)
                    joint = joint + j
                elif want_joint:   # 横の結合があるときは、揺れた0/1の組み合わせが何割だったかを数える
                    nj = int(np.prod([GROUPS[g] for g in want_joint]))
                    joint = joint + np.eye(nj)[codes(V, want_joint)]
                n += 1
        return {g: m / n for g, m in marg.items()}, (joint / n if want_joint else None)

    def grad(s, W, V0, free, K):
        """押さえた時（データ）− 揺らした時（K回の時間平均）。free の組の条件付きの学び。"""
        P = s.P; m = len(V0); hc = W @ P['Ww'] + P['bh']; vb = W @ P['B'] + P['bv']
        ph0 = sig(hc + V0 @ P['Wv']); V = V0.copy(); EV = 0; Eh = 0; EVh = 0
        if s.init == 'random':   # 揺らす側を答えから始めず、問いに答える時と同じく乱数から始める
            for g in free: V[:, OFF[g]:OFF[g + 1]] = np.eye(GROUPS[g])[s.rng.integers(GROUPS[g], size=m)]
        if s.init == 'mf': V = s.mf_start(W, V0, free, 20)   # 問いに答える時と同じく、真ん中から始めた所から揺らす
        EVV = 0
        for _ in range(K):
            s._sweep(V, hc, vb, free)
            ph = sig(hc + V @ P['Wv'])
            EV = EV + V / K; Eh = Eh + ph / K; EVh = EVh + V.T @ ph / (K * m)
            if s.lateral: EVV = EVV + V.T @ V / (K * m)
        g = dict(Ww=W.T @ (ph0 - Eh) / m, Wv=V0.T @ ph0 / m - EVh, B=W.T @ (V0 - EV) / m,
                 bv=(V0 - EV).mean(0), bh=(ph0 - Eh).mean(0))
        if s.lateral:
            d = (V0.T @ V0 / m - EVV) * s.Lmask; g['L'] = (d + d.T) / 2
        return g

    def step(s, g, lr):
        s.t += 1
        for k in s.P:
            s.M[k] = .9 * s.M[k] + .1 * g[k]; s.Vv[k] = .999 * s.Vv[k] + .001 * g[k] ** 2
            s.P[k] += lr * (s.M[k] / (1 - .9 ** s.t)) / (np.sqrt(s.Vv[k] / (1 - .999 ** s.t)) + 1e-8)


def random_free(rng):
    while True:
        f = [g for g in range(NG) if rng.random() < 0.5]
        if f: return f


def train_rbm(W, V, cfg, rng, log):
    net = AnyRBM(cfg['H'], rng, cfg['init'], bool(cfg['lateral']), cfg['start'])
    for e in range(cfg['epochs']):
        perm = rng.permutation(len(W))
        for i in range(0, len(W), 100):
            b = perm[i:i + 100]; free = random_free(rng)
            net.step(net.grad(W[b], V[b], free, cfg['K']), cfg['lr'])
        log(f'  p-bitのネットワーク {e + 1}/{cfg["epochs"]}')
    return net


# ---- 普通のAI ----
class MLP:
    def __init__(s, nin, nout, H, rng):
        s.P = dict(W1=rng.normal(0, np.sqrt(2 / nin), (nin, H)), b1=np.zeros(H), W2=rng.normal(0, np.sqrt(1 / H), (H, nout)), b2=np.zeros(nout))
        s.M = {k: 0 * v for k, v in s.P.items()}; s.Vv = {k: 0 * v for k, v in s.P.items()}; s.t = 0

    def logits(s, X):
        return np.maximum(X @ s.P['W1'] + s.P['b1'], 0) @ s.P['W2'] + s.P['b2']

    def fit_batch(s, X, T, groups, lr=1e-3):
        P = s.P; h = np.maximum(X @ P['W1'] + P['b1'], 0); lg = h @ P['W2'] + P['b2']; d = np.zeros_like(lg)
        for a, b, w in groups: d[:, a:b] = w[:, None] * (T[:, a:b] - softmax(lg[:, a:b]))
        d /= len(X); dh = (d @ P['W2'].T) * (h > 0)
        g = dict(W1=X.T @ dh, b1=dh.sum(0), W2=h.T @ d, b2=d.sum(0)); s.t += 1
        for k in P:
            s.M[k] = .9 * s.M[k] + .1 * g[k]; s.Vv[k] = .999 * s.Vv[k] + .001 * g[k] ** 2
            P[k] += lr * (s.M[k] / (1 - .9 ** s.t)) / (np.sqrt(s.Vv[k] / (1 - .999 ** s.t)) + 1e-8)


def onehot_joint(V, groups):
    c = codes(V, groups); n = int(np.prod([GROUPS[g] for g in groups]))
    return np.eye(n)[c]


def query_input(W, V, free):
    clamp = [g for g in range(NG) if g not in free]
    return np.concatenate([W] + [V[:, OFF[g]:OFF[g + 1]] for g in clamp], 1)


def train_mlp_each(W, V, cfg, rng):
    nets = {}
    for q, free in QUERIES.items():
        X = query_input(W, V, free); T = onehot_joint(V, free)
        net = MLP(X.shape[1], T.shape[1], cfg['mlp_hidden'], rng); one = np.ones(len(X))
        for e in range(cfg['mlp_epochs']):
            perm = rng.permutation(len(X))
            for i in range(0, len(X), 100):
                b = perm[i:i + 100]; net.fit_batch(X[b], T[b], [(0, T.shape[1], one[b])])
        nets[q] = net
    return nets


def mask_input(W, V, free):
    X = V.copy(); M = np.ones((len(V), NG))
    for g in free: X[:, OFF[g]:OFF[g + 1]] = 0; M[:, g] = 0
    return np.concatenate([W, X, M], 1)


def train_mlp_mask(W, V, cfg, rng):
    net = MLP(9 + NVIS + NG, NVIS, cfg['mlp_hidden'], rng)
    for e in range(cfg['mlp_epochs']):
        perm = rng.permutation(len(W))
        for i in range(0, len(W), 100):
            b = perm[i:i + 100]; free = random_free(rng)
            grp = [(OFF[g], OFF[g + 1], np.ones(len(b))) for g in free]
            net.fit_batch(mask_input(W[b], V[b], free), V[b], grp)
    return net


# ---- 正解（本物の動きを数えた割合）----
def truth_counts(cfg, rng):
    W, V = [], []
    for _ in range(cfg['truth_rooms']):
        r = make_room(cfg, rng); w, v = make_xy(r, rng, cfg['truth_steps']); W.append(w); V.append(v)
    W = np.concatenate(W); V = np.concatenate(V); out = {}
    for q, free in QUERIES.items():
        clamp = [g for g in range(NG) if g not in free]; ks = key_of(W, V, clamp); cs = codes(V, free)
        n = int(np.prod([GROUPS[g] for g in free])); d = {}
        for k, c in zip(ks, cs):
            if k not in d: d[k] = np.zeros(n)
            d[k][c] += 1
        out[q] = d
    return out


def evaluate(pred, truth_d, W, V, free, clamp, min_count):
    """全変動距離（予想の割合と本物の割合のずれ、0〜1）と、本物で一番多い答えを一番に挙げた割合"""
    ks = key_of(W, V, clamp); tv, top, used = [], [], 0
    for i, k in enumerate(ks):
        t = truth_d.get(k)
        if t is None or t.sum() < min_count: continue
        t = t / t.sum(); p = pred[i] / pred[i].sum(); used += 1
        tv.append(0.5 * np.abs(p - t).sum()); top.append(float(t[p.argmax()] == t.max()))
    return dict(tv=float(np.mean(tv)), top=float(np.mean(top)), n=used)


def main(seed, out, cfg):
    rng = np.random.default_rng(seed); log = lambda *a: print(*a, flush=True)
    W, V = [], []
    for _ in range(cfg['n_rooms']):
        r = make_room(cfg, rng); w, v = make_xy(r, rng, cfg['steps_per_room']); W.append(w); V.append(v)
    W = np.concatenate(W); V = np.concatenate(V)
    tr = np.random.default_rng(seed + 10 ** 6)
    truth = truth_counts(cfg, tr)
    test_rooms = [make_room(cfg, tr) for _ in range(cfg['test_rooms'])]
    Wt, Vt = map(np.concatenate, zip(*[make_xy(r, tr, cfg['test_steps']) for r in test_rooms]))
    sec = {}
    t0 = time.time(); net = train_rbm(W, V, cfg, rng, log); sec['rbm'] = time.time() - t0
    os.makedirs(out, exist_ok=True); np.savez(f'{out}/rbm_seed{seed}.npz', **net.P)
    t0 = time.time(); each = train_mlp_each(W, V, cfg, rng); sec['mlp_each'] = time.time() - t0
    t0 = time.time(); mask = train_mlp_mask(W, V, cfg, rng); sec['mlp_mask'] = time.time() - t0
    res = dict(seed=seed, cfg=cfg, sec=sec, q={})
    for q, free in QUERIES.items():
        clamp = [g for g in range(NG) if g not in free]
        _, J = net.run(Wt, Vt, free, cfg['sweeps'], cfg['burn'], want_joint=free, anneal=cfg['anneal'], b0=cfg['b0'])
        p_each = softmax(each[q].logits(query_input(Wt, Vt, free)))
        lg = mask.logits(mask_input(Wt, Vt, free)); ps = [softmax(lg[:, OFF[g]:OFF[g + 1]]) for g in free]
        pm = ps[0]
        for p in ps[1:]: pm = (pm[:, :, None] * p[:, None, :]).reshape(len(Wt), -1)
        res['q'][q] = {name: evaluate(P, truth[q], Wt, Vt, free, clamp, cfg['min_count'])
                       for name, P in [('rbm', J), ('mlp_each', p_each), ('mlp_mask', pm)]}
        log(q, {k: (round(v['tv'], 4), round(v['top'], 4), v['n']) for k, v in res['q'][q].items()})
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f'{out}/seed{seed}.json', 'w'), ensure_ascii=False, indent=1)
    return res


CFG = dict(n_rooms=4, steps_per_room=20000, H=128, K=20, epochs=20, lr=0.003, sweeps=200, burn=20,
           mlp_hidden=128, mlp_epochs=30, truth_rooms=200, truth_steps=20000, test_rooms=4, test_steps=2500, min_count=20, init='data', lateral=0, anneal=0, b0=1.0, start='random', slip=0.0)

if __name__ == '__main__':
    cfg = dict(CFG)
    for a in sys.argv[3:]:
        k, v = a.split('='); cfg[k] = type(CFG[k])(v)
    main(int(sys.argv[1]), sys.argv[2], cfg)
