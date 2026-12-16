# s10（12-07 夜）：手もp-bitにして、ネットワークごと落ち着かせて道を探す（外の計算機は最後に読むだけ）。
# ネットワーク：状態ごとに「濡れ」のp-bitが写しK個（0/1）、「手」のp-bitの組が1つ（5つのうち1つが1、温度Tのボルツマン）。
#  濡れ：p = γ × Σ_行き先 確からしさ[s, 今の手, j] × 写しの0/1[行き先]   … 足し合わせは本物なら電流が合わさるだけ
#  手  ：手ごとの入力 Q(s,a) = Σ_行き先 確からしさ[s,a,j] × m[行き先]，m＝濡れの揺らぎの平均（漏れのある積分＝中間の値）
#        手の組は exp(Q/T) の割合で1つ選ぶ。温度 T をだんだん下げる（焼きなまし）。
#  ゴールの濡れは1に押さえる。どの p-bit も自分の近くの値だけを見る（外で一番を探す計算はしない）。
#  答え：最後の一定時間に各状態の手の組がどれを一番長く選んでいたか（手の揺らぎの平均）。
# 偏り：手は全写しで共通、世界の偶然は写しごとに毎回引き直す → 手を決めた上での濡れの平均は偏らない（s6 の直しと同じ形）。
# 比べ：同じ予想の表での正確な計算（割引ありの値反復＝同じ問い）、締め切りつきの正確な計算、本物の世界の上限。
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s9
from s9 import WindRoom, build_tables, goal_set, bfs, keep_table, NA


def vi_disc(idx, pr, g, gamma, tol=1e-6, max_it=2000):
    v = g.astype(float); it = 0
    while it < max_it:
        q = gamma * (pr * v[idx]).sum(-1); q[g] = 1; nv = q.max(-1); nv[g] = 1; it += 1
        if np.abs(nv - v).max() < tol: v = nv; break
        v = nv
    q = gamma * (pr * v[idx]).sum(-1)
    return v, q, it


def settle(idx, pr, g, cfg, rng, rec=False):
    NS = len(g); K = cfg['K']; gamma = cfg['gamma']; ticks = cfg['ticks']; tau = cfg['tau']; ar = np.arange(NS)
    w = np.zeros((K, NS), bool); w[:, g] = True
    m = g.astype(float); a = rng.integers(NA, size=NS)
    cnt = np.zeros((NS, NA)); read_from = int(ticks * (1 - cfg['read_frac']))
    T0, T1 = cfg['T0'], cfg['T1']; trace = []
    for t in range(ticks):
        T = T0 * (T1 / T0) ** (t / max(ticks - 1, 1))
        Q = (pr * m[idx]).sum(-1)                                     # 手の組の入力（中間の値を読む）
        z = (Q - Q.max(-1, keepdims=True)) / T; p_a = np.exp(z); p_a /= p_a.sum(-1, keepdims=True)
        u = rng.random((NS, 1)); a = np.minimum((u > p_a.cumsum(-1)).sum(-1), NA - 1)
        ii = idx[ar, a]; pp = pr[ar, a]                                # 今の手での濡らす強さ
        p = gamma * (pp[None] * w[:, ii]).sum(-1)                     # K×NS
        w = rng.random((K, NS)) < p; w[:, g] = True
        m += (w.mean(0) - m) / tau; m[g] = 1                           # 漏れのある積分（時間平均）
        if t >= read_from: cnt[ar, a] += 1
        if rec and t % 50 == 0: trace.append(m.copy())
    pol = cnt.argmax(-1)
    return m, pol, trace


def episode_policy(pol_fn, tidx, tpr, g, s0, H, rng):
    s = s0
    for t in range(H):
        if g[s]: return 1
        a = pol_fn(s, H - t); j = rng.choice(tpr.shape[2], p=tpr[s, a]); s = tidx[s, a, j]
    return int(g[s])


def vi_deadline(idx, pr, g, H):
    R = [g.astype(float)]
    for k in range(H):
        v = (pr * R[-1][idx]).sum(-1).max(-1); v[g] = 1; R.append(v)
    return np.array(R)


def eval_room(seed, net, cfg, n_q, n_rep):
    room = WindRoom(seed, cfg); T = build_tables(room, net, cfg)
    nidx, npr, nnd = T['nn']; tidx, tpr, tnd = T['true']
    rng = np.random.default_rng(seed + 7); srng = np.random.default_rng(seed + 99)   # 問いの選び方とネットワークの揺らぎは別の乱数
    res = {m: [] for m in ('true_dl', 'vi_dl', 'vi_disc', 'settle')}; info = dict(vi_it=[], est_err=[], agree=[], NS=room.NS,
            mean_distinct=float(nnd.mean()))
    nq = 0; tries = 0; p2, nkeep = keep_table(nidx, npr, nnd, cfg['keep'])
    while nq < n_q and tries < 50 * n_q:
        tries += 1
        s0 = rng.integers(room.NS); gp = room.cells[rng.integers(room.NS)]; g = goal_set(room, gp)
        if g[s0]: continue
        L = bfs(room, s0, g)
        if L is None or L < cfg['min_L']: continue
        H = int(np.ceil(L * cfg['slack_mult'])) + cfg['slack_add']; nq += 1
        Rt = vi_deadline(tidx, tpr, g, H); Rn = vi_deadline(nidx, npr, g, H)
        v, q, it = vi_disc(nidx, npr, g, cfg['gamma']); info['vi_it'].append(it); pol_vi = q.argmax(-1)
        m, pol_s, tr = settle(nidx, npr, g, cfg, srng, rec=True)
        errs = [float(np.abs(x - v)[~g].mean()) for x in tr]; hit = [i * 50 for i, e in enumerate(errs) if e < cfg['settle_err']]
        info.setdefault('settle_tick', []).append(hit[0] if hit else cfg['ticks']); info.setdefault('err_curve', []).append(errs)
        info['est_err'].append(float(np.abs(m - v)[~g].mean()))
        # 手の一致（正確な計算で同点に近い手は一致とみなす）
        ok = q[np.arange(room.NS), pol_s] >= q.max(-1) - 1e-3 * np.maximum(q.max(-1), 1e-9) - 1e-6
        info['agree'].append(float(ok[~g].mean()))
        def dl(R, idx_, pr_):
            def f(s, left):
                Rk = R[min(left - 1, len(R) - 1)]; qq = (pr_[s] * Rk[idx_[s]]).sum(-1); return int(qq.argmax())
            return f
        fns = dict(true_dl=dl(Rt, tidx, tpr), vi_dl=dl(Rn, nidx, npr), vi_disc=lambda s, l: int(pol_vi[s]), settle=lambda s, l: int(pol_s[s]))
        for k, f in fns.items():
            res[k].append(np.mean([episode_policy(f, tidx, tpr, g, s0, H, np.random.default_rng(1000 * nq + r)) for r in range(n_rep)]))
    out = dict(n_q=nq, success={k: float(np.mean(v)) for k, v in res.items()},
               vi_iters_mean=float(np.mean(info['vi_it'])), est_err_mean=float(np.mean(info['est_err'])), agree_mean=float(np.mean(info['agree'])), settle_tick_mean=float(np.mean(info['settle_tick'])), err_curve_mean=np.mean(info['err_curve'], 0).round(4).tolist(),
               NS=room.NS, mean_distinct=info['mean_distinct'], terms_vi_per_iter=int(nnd.sum()), terms_keep_per_iter=nkeep)
    return out


CFG = dict(s9.CFG); CFG.update(n=24, R=10, levels=[0.3, 0.8, 1.5, 2.3, 3.2, 4.2], gamma=0.95, K=8, ticks=1500, tau=100, T0=0.05, T1=0.0005, read_frac=0.2, settle_err=0.02)
CFG.update(ticks=3000, K=8, tau=200)   # 12-07 下見（部屋0）で固定

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--rooms', default='0'); ap.add_argument('--nq', type=int, default=20); ap.add_argument('--rep', type=int, default=20)
    ap.add_argument('--out', default='dev'); ap.add_argument('--set', default='')
    a = ap.parse_args(); cfg = dict(CFG)
    if a.set: cfg.update(json.loads(a.set))
    os.makedirs(os.path.join(HERE, a.out), exist_ok=True)
    rng = np.random.default_rng(0); net = s9.train_nn(cfg, rng)
    allr = {}
    for r in [int(x) for x in a.rooms.split(',')]:
        t0 = time.time(); o = eval_room(r, net, cfg, a.nq, a.rep); o['sec'] = time.time() - t0; allr[r] = o; print(r, json.dumps(o), flush=True)
    json.dump(dict(cfg=cfg, rooms=allr), open(os.path.join(HERE, a.out, 'result.json'), 'w'), indent=1)
