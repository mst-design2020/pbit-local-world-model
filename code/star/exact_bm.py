# ★段0：隠れを解析的に消した、組（one-hot）のボルツマンマシンの厳密な学習と読み出し。
# s4 の AnyRBM（code/followup/anydir.py）と同じつなぎ方・同じパラメータの形：
#   条件 W（周り3×3、常にクランプ）、可視 V（組ごとの one-hot）、隠れ h（0/1）。
#   score(V) = V·(W B + bv) + ½ Vᵀ L V + Σ_j softplus(W Ww + V Wv + bh + 掛け算項)_j
#   L は組どうしの横の結合（同じ組の中は 0、対称）。どの組どうしをつなぐかは Lmask で決める。
# 掛け算項（factored 3-way、Taylor・Hinton 2009 型）：隠れへの入力に Σ_f (W A)_f (V Bv)_f C_{jf} を足す。
# 厳密：クランプしていない組（free）の組み合わせを全部数え、条件付き分布 p(free | clamp, W) を出す。
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'followup'))
from e22_core import softmax, sig
from anydir import AnyRBM, GROUPS, OFF, NG, NVIS


def softplus(x):
    return np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))


def sp_sig(x):
    """softplus と sigmoid を exp 1回で"""
    e = np.exp(-np.abs(x)); r = 1 / (1 + e)
    return np.maximum(x, 0) + np.log1p(e), np.where(x >= 0, r, e * r)


def lateral_mask(pairs):
    """pairs：つなぐ組の対の一覧。同じ組の中はつながない。"""
    M = np.zeros((NVIS, NVIS))
    for g, k in pairs:
        if g == k: continue
        M[OFF[g]:OFF[g + 1], OFF[k]:OFF[k + 1]] = 1; M[OFF[k]:OFF[k + 1], OFF[g]:OFF[g + 1]] = 1
    return M


def all_pairs(groups):
    return [(g, k) for g in groups for k in groups if g < k]


_CFG_CACHE = {}


def configs(free):
    """free の組の組み合わせを全部（行優先、anydir.codes と同じ並び）。NVIS 幅の one-hot で返す。"""
    key = tuple(free)
    if key not in _CFG_CACHE:
        rows = []
        for vals in itertools.product(*[range(GROUPS[g]) for g in free]):
            v = np.zeros(NVIS)
            for g, x in zip(free, vals): v[OFF[g] + x] = 1
            rows.append(v)
        _CFG_CACHE[key] = np.array(rows)
    return _CFG_CACHE[key]


class ExactBM(AnyRBM):
    """AnyRBM と同じパラメータ。厳密な学習（grad_exact）・厳密な読み出し（cond_exact）を足したもの。
    CD 型の学習（grad）とサンプリングの読み出し（run）は AnyRBM のまま使える。"""
    def __init__(s, H, rng, Lmask, F=0, init='data', start='mf', chunk=256):
        super().__init__(H, rng, init, True, start)
        s.Lmask = Lmask.copy(); s.F = F; s.chunk = chunk; s.chunk0 = chunk
        if F:
            s.P['A'] = rng.normal(0, .01, (9, F)); s.P['Bv'] = rng.normal(0, .01, (NVIS, F)); s.P['C'] = rng.normal(0, .01, (s.H, F))
        s.M = {k: 0 * v for k, v in s.P.items()}; s.Vv = {k: 0 * v for k, v in s.P.items()}

    def nparams(s):
        n = 0
        for k, v in s.P.items():
            n += int(s.Lmask.sum() // 2) if k == 'L' else v.size
        return n

    # ---- 共通の計算 ----
    def _pre(s, W, Vc):
        P = s.P; hc = W @ P['Ww'] + P['bh'] + Vc @ P['Wv']; vb = W @ P['B'] + P['bv']
        a = W @ P['A'] if s.F else None
        return hc, vb, a

    def _act(s, hc, a, Vc, Cf):
        """隠れへの入力 (m, k, H)。Vc はクランプした側（free は 0）、Cf は free の組み合わせ (k, NVIS)。"""
        P = s.P; act = hc[:, None, :] + (Cf @ P['Wv'])[None]
        if s.F:
            b = (Vc @ P['Bv'])[:, None, :] + (Cf @ P['Bv'])[None]          # (m, k, F)
            act = act + (a[:, None, :] * b) @ P['C'].T
            return act, b
        return act, None

    def _scores(s, W, Vc, free, keep=False):
        P = s.P; Cf = configs(free); hc, vb, a = s._pre(W, Vc); L = P['L'] * s.Lmask
        s.chunk = max(4, min(s.chunk0, int(2e6 // (len(W) * max(s.H, s.F or 1)))))   # メモリを抑える（結果は変わらない）
        base = vb @ Cf.T + Vc @ L @ Cf.T + 0.5 * np.einsum('ki,ij,kj->k', Cf, L, Cf)[None]
        out = np.empty((len(W), len(Cf))); s._kept = [] if (keep and len(W) * len(Cf) * s.H <= 2e7) else None
        for i in range(0, len(Cf), s.chunk):
            act, b = s._act(hc, a, Vc, Cf[i:i + s.chunk])
            if s._kept is not None:
                sp, sg = sp_sig(act); s._kept.append((sg, b))
            else:
                sp = softplus(act)
            out[:, i:i + s.chunk] = sp.sum(-1)
        return base + out, Cf, hc, vb, a

    def cond_exact(s, W, V, free):
        """p(free の組み合わせ | クランプ, W)。(m, 組み合わせ数)。"""
        Vc = V.copy()
        for g in free: Vc[:, OFF[g]:OFF[g + 1]] = 0
        sc, *_ = s._scores(W, Vc, free)
        return softmax(sc)

    def grad_exact(s, W, V0, free):
        """log p(V0 の free | クランプ, W) の厳密な勾配（バッチ平均）。"""
        P = s.P; m = len(W); Vc = V0.copy()
        for g in free: Vc[:, OFF[g]:OFF[g + 1]] = 0
        sc, Cf, hc, vb, a = s._scores(W, Vc, free, keep=True); q = softmax(sc)          # (m, k)
        EV = Vc + q @ Cf
        # データ側
        full0 = W @ P['Ww'] + P['bh'] + V0 @ P['Wv']
        if s.F:
            bb0 = V0 @ P['Bv']; full0 = full0 + (a * bb0) @ P['C'].T
        ph0 = sig(full0)
        Eph = np.zeros((m, s.H)); EVh_free = np.zeros((NVIS, s.H))
        if s.F:
            gC = np.zeros_like(P['C']); gA_t = np.zeros((m, s.F)); gB_t = np.zeros((NVIS, s.F)); gB_c = np.zeros((m, s.F))
        for n_, i in enumerate(range(0, len(Cf), s.chunk)):
            C_ = Cf[i:i + s.chunk]; qq = q[:, i:i + s.chunk]
            if s._kept is not None: sg, b = s._kept[n_]
            else:
                act, b = s._act(hc, a, Vc, C_); sg = sig(act)
            qs = qq[:, :, None] * sg                                          # (m, k, H)
            Eph += qs.sum(1); EVh_free += C_.T @ qs.sum(0)
            if s.F:
                sC = qs @ P['C']                   # Σ_j q sig_j C_jf
                ab = (a[:, None, :] * b).reshape(-1, s.F); gC += qs.reshape(-1, s.H).T @ ab
                gA_t += (sC * b).sum(1)                                       # → W^T (.)
                gB_c += sC.sum(1)                                             # Vc 側（a_f を掛けて後で）
                gB_t += C_.T @ (sC * a[:, None, :]).sum(0)
        EVh = Vc.T @ Eph + EVh_free
        g = dict(Ww=W.T @ (ph0 - Eph) / m, bh=(ph0 - Eph).mean(0), Wv=(V0.T @ ph0 - EVh) / m,
                 B=W.T @ (V0 - EV) / m, bv=(V0 - EV).mean(0))
        EVV = Vc.T @ Vc + Vc.T @ (q @ Cf) + (q @ Cf).T @ Vc + Cf.T @ (q.sum(0)[:, None] * Cf)
        d = (V0.T @ V0 - EVV) / m * s.Lmask; g['L'] = (d + d.T) / 2
        if s.F:
            C = P['C']; gC0 = ph0.T @ (a * bb0)
            g['C'] = (gC0 - gC) / m
            g['A'] = W.T @ ((ph0 @ C) * bb0 - gA_t) / m
            g['Bv'] = (V0.T @ ((ph0 @ C) * a) - (Vc.T @ (gB_c * a) + gB_t)) / m
        return g

    def loglik(s, W, V0, free):
        Vc = V0.copy()
        for g in free: Vc[:, OFF[g]:OFF[g + 1]] = 0
        sc, Cf, *_ = s._scores(W, Vc, free)
        idx = np.zeros(len(W), int)
        for g in free: idx = idx * GROUPS[g] + V0[:, OFF[g]:OFF[g + 1]].argmax(1)
        lse = np.log(np.exp(sc - sc.max(1, keepdims=True)).sum(1)) + sc.max(1)
        return float((sc[np.arange(len(W)), idx] - lse).mean())
