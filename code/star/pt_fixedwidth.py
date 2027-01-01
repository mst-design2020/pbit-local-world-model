# ★段0-2：全結合（A・A′）の読み出し。s5 と同じ温度の入れ替えつきサンプリング（tama.AnyNet.sample_pt と同じ手順）に、
# 固定幅の停止規則（Flegal ほか 2008、バッチ平均法）を足したもの。計画 §3。
# 各問いで数える値は「真の分布で確率が 0 でない組み合わせ」と「それ以外」の1枠。β=1 の系列だけを数える。
# 最初の min_sweeps 回のあと check_every 回ごとに、連続30等分のバッチ平均から各値の 95% 区間の半幅（t(29)）を出し、
# 半幅の和の半分が target 以下になった行から止める（値ごとの区間の和で、同時の区間ではない）。max_sweeps で打ち切る。
import numpy as np
from e22_core import sig
T29 = 2.045229642132703   # t(29, 0.975)


def halfwidth(codes, n, ncand, nb=30):
    """codes: (n,) 各回の値の番号（0..ncand-1、ncand＝それ以外）。各値の割合と、半幅の和の半分"""
    L = n // nb; x = codes[:L * nb].reshape(nb, L); hw = 0.0; p = np.zeros(ncand + 1)
    for c in range(ncand + 1):
        bm = (x == c).mean(1); p[c] = (codes[:n] == c).mean(); hw += T29 * bm.std(ddof=1) / np.sqrt(nb)
    return p, hw / 2


def sample_pt_fw(net, W, V0, freeM, cfg, targets, cands, target=0.005, min_sweeps=1000, check_every=500,
                 max_sweeps=20000, fixed=None):
    """cands[i]：行 i の候補（値の組の tuple の一覧）。fixed を与えると、その回数で止める（再現の確かめ用、s5 と同じ）。
    返す：各行の {候補: 割合, 'other': 割合}、止まった回数、半幅の和の半分"""
    betas = [float(b) for b in cfg['betas'].split(',')]; P = net.P; m = len(W)
    hc = W @ P['Ww'] + P['bh']; vb = W @ P['B'] + P['bv']
    Vs = [net.mf_start(W, V0, freeM, cfg['mf_iters']) for _ in betas]
    lut = [{c: j for j, c in enumerate(cs)} for cs in cands]; ncand = [len(cs) for cs in cands]
    cap = fixed if fixed else max_sweeps
    codes = np.full((m, cap), -1, np.int16); active = np.ones(m, bool); stop = np.full(m, cap); n = 0
    out_p = [None] * m; out_hw = np.full(m, np.nan)
    for t in range(cfg['burn'] + cap):
        Es = []
        for k, b in enumerate(betas):
            net.sweep(Vs[k], hc, vb, freeM, b)
            h = (net.rng.random((m, net.H)) < sig(b * (hc + Vs[k] @ P['Wv']))) * 1.
            Es.append(net.energy(Vs[k], h, hc, vb))
        for k in range(len(betas) - 1):
            sw = net.rng.random(m) < np.minimum(1, np.exp((betas[k] - betas[k + 1]) * (Es[k] - Es[k + 1])))
            tmp = Vs[k][sw].copy(); Vs[k][sw] = Vs[k + 1][sw]; Vs[k + 1][sw] = tmp
            te = Es[k][sw].copy(); Es[k][sw] = Es[k + 1][sw]; Es[k + 1][sw] = te
        if t < cfg['burn']: continue
        vals = np.stack([Vs[0][:, net.sl(g)].argmax(1) for g in targets], 1)
        for i in np.flatnonzero(active):
            codes[i, n] = lut[i].get(tuple(vals[i]), ncand[i])
        n += 1
        last = (n == cap)
        if fixed and not last: continue
        if last or (n >= min_sweeps and (n - min_sweeps) % check_every == 0):
            for i in np.flatnonzero(active):
                p, hw = halfwidth(codes[i], n, ncand[i])
                if last or hw <= target:
                    active[i] = False; stop[i] = n; out_hw[i] = hw
                    out_p[i] = {c: float(p[j]) for j, c in enumerate(cands[i])}; out_p[i]['other'] = float(p[-1])
            if not active.any(): break
    return out_p, stop, out_hw
