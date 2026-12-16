# 順番に答える小さなp-bitのネットワークのつながり：次に起きること4つの組（ずれx・ずれy・次の速さx・y）を1つずつ答える。
# k番目のネットワークは、条件（周り・速さ・手）と、それまでに答えた組を押さえて、k番目の組（3通り）だけを揺らす。
# 順番は決め打ちしない：学んだデータの一部を取っておき、「次にどの組を答えると当たるか」をネットワークに確かめさせて1つずつ選ぶ。
import numpy as np, itertools
from e22_core import sample_groups, softmax, sig

class Adam:
    def __init__(s, p): s.p = p; s.M = {k: 0 * v for k, v in p.items()}; s.V = {k: 0 * v for k, v in p.items()}; s.t = 0
    def step(s, g, lr):
        s.t += 1
        for k in s.p:
            s.M[k] = .9 * s.M[k] + .1 * g[k]; s.V[k] = .999 * s.V[k] + .001 * g[k] ** 2
            s.p[k] += lr * (s.M[k] / (1 - .9 ** s.t)) / (np.sqrt(s.V[k] / (1 - .999 ** s.t)) + 1e-8)

class SmallRBM:
    """条件 c を押さえ、答え y（3通りのうち1つ）と隠れ h（0/1）を揺らす条件付きRBM"""
    def __init__(s, nc, H, rng, K=20):
        s.rng, s.H, s.K = rng, H, K
        s.Wc = rng.normal(0, .01, (nc, H)); s.Wy = rng.normal(0, .01, (3, H)); s.B = np.zeros((nc, 3)); s.by = np.zeros(3); s.bh = np.zeros(H)
        s.opt = Adam(dict(Wc=s.Wc, Wy=s.Wy, B=s.B, by=s.by, bh=s.bh))
    def grad(s, c, y0):   # 押さえた時 − 揺らした時（K回の時間平均＝中間の値で数える。K=0は揺らし続けた極限）
        if s.K == 0:
            mm = len(c); hc = c @ s.Wc + s.bh; Y3 = np.eye(3); act = hc[:, None] + (Y3 @ s.Wy)[None]
            p = softmax(c @ s.B + s.by + np.logaddexp(0, act).sum(-1)); pa = sig(act); ph0 = sig(hc + y0 @ s.Wy)
            Eh = np.einsum('mk,mkh->mh', p, pa); Eyh = np.einsum('mk,mkh->kh', p, pa) / mm
            return dict(Wc=(c.T @ ph0 - c.T @ Eh) / mm, Wy=y0.T @ ph0 / mm - Eyh, B=(c.T @ y0 - c.T @ p) / mm, by=y0.mean(0) - p.mean(0), bh=ph0.mean(0) - Eh.mean(0))
        mm = len(c); hc = c @ s.Wc + s.bh; yb = c @ s.B + s.by; ph0 = sig(hc + y0 @ s.Wy); y = y0.copy(); Ey = 0; Eh = 0; Eyh = 0
        for _ in range(s.K):
            h = (s.rng.random((mm, s.H)) < sig(hc + y @ s.Wy)) * 1.
            y = sample_groups(h @ s.Wy.T + yb, [(0, 3)], s.rng); ph = sig(hc + y @ s.Wy)
            Ey = Ey + y / s.K; Eh = Eh + ph / s.K; Eyh = Eyh + y.T @ ph / (s.K * mm)
        return dict(Wc=(c.T @ ph0 - c.T @ Eh) / mm, Wy=y0.T @ ph0 / mm - Eyh, B=(c.T @ y0 - c.T @ Ey) / mm, by=y0.mean(0) - Ey.mean(0), bh=ph0.mean(0) - Eh.mean(0))
    def fit(s, C, Y, epochs, lr):
        for e in range(epochs):
            perm = s.rng.permutation(len(C))
            for i in range(0, len(C), 100): s.opt.step(s.grad(C[perm[i:i+100]], Y[perm[i:i+100]]), lr)
    def predict(s, C, sweeps=200, burn=20):   # 中間の値：揺らし続けて各答えが何割だったか
        hc = C @ s.Wc + s.bh; yb = C @ s.B + s.by; y = sample_groups(yb, [(0, 3)], s.rng); acc = 0
        for t in range(sweeps):
            h = (s.rng.random((len(C), s.H)) < sig(hc + y @ s.Wy)) * 1.; lg = h @ s.Wy.T + yb
            y = sample_groups(lg, [(0, 3)], s.rng)
            if t >= burn: acc = acc + softmax(lg)
        return acc / (sweeps - burn)

class Chain:
    def __init__(s, nc, H, rng, epochs=20, lr=0.003, K=20, val_frac=0.2, log=print):
        s.nc, s.H, s.rng, s.epochs, s.lr, s.K, s.val_frac, s.log = nc, H, rng, epochs, lr, K, val_frac, log
    def fit(s, C, Y):
        n = len(C); perm = s.rng.permutation(n); nv = int(n * s.val_frac); va, tr = perm[:nv], perm[nv:]
        G = [Y[:, 3 * g:3 * g + 3] for g in range(4)]
        order, nets, left = [], [], [0, 1, 2, 3]
        while left:   # 次にどの組を答えるか：取っておいたデータで一番当たる組を選ぶ
            best = None
            for g in left:
                Xc = np.concatenate([C] + [G[o] for o in order], 1)
                net = SmallRBM(Xc.shape[1], s.H, s.rng, s.K); net.fit(Xc[tr], G[g][tr], s.epochs, s.lr)
                a = float((net.predict(Xc[va], 60, 10).argmax(1) == G[g][va].argmax(1)).mean())
                if best is None or a > best[0]: best = (a, g, net)
            s.log(f'  順番{len(order) + 1}つ目：組{best[1]}（取っておいたデータで当たり {best[0]:.3f}）')
            order.append(best[1]); nets.append(best[2]); left.remove(best[1])
        s.order, s.nets = order, nets
        return s
    def joint(s, Ca, sweeps=200, burn=20):
        """81通り（ずれx・ずれy・速さx・y の順）の確からしさ。前の組の3通りずつを押さえて次を揺らす。"""
        m = len(Ca); J = np.zeros((m,) + (3,) * 4)
        for vals in itertools.product(range(3), repeat=4):   # vals は order の順の答え
            p = np.ones(m); prev = []
            for k, g in enumerate(s.order):
                Xc = np.concatenate([Ca] + [np.eye(3)[[vals[j]] * m] for j in range(k)], 1)
                key = (k, vals[:k])
                if key not in s._cache: s._cache[key] = s.nets[k].predict(Xc, sweeps, burn)
                p = p * s._cache[key][:, vals[k]]
            idx = [0] * 4
            for k, g in enumerate(s.order): idx[g] = vals[k]
            J[(slice(None),) + tuple(idx)] = p
        return J.reshape(m, 81)
    def predict_joint(s, Ca, sweeps=200, burn=20):
        s._cache = {}; return s.joint(Ca, sweeps, burn)
