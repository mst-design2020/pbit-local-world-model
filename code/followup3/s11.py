# s11（12-08 0時〜）：場所ごとに自分で冷えるネットワーク（本人「冷やし方に行こうよ」「やってみてくれ」）。
# s10 のネットワークと同じ（濡れの写しK・手の組・漏れのある積分 m）。違いは温度と止め方：
#  温度：状態ごとに T_s = c × （その場所の手の入力 Q(s,·) の見積もりの揺らぎの大きさ）。
#        揺らぎの大きさは、写しK個・積分の長さ tau の時間平均から出る標準誤差 sqrt((Q(1-Q)+1/(K tau)) / (K tau)) の手の平均。
#        ＝「自分の中間の値がまだどれだけ当てにならないか」がそのまま温度。外から決めた冷やす予定はない。
#        手の差が揺らぎより十分大きくなった所から自然に冷えて（決まって）いき、差が出ない所は揺れ続ける。
#  止め方：各状態で「手が前の回から変わったか」の漏れのある平均（長さ W）を持ち、
#          ゴール以外の全状態の平均が stop_frac を下回ったらネットワークが自分で止める（安定点の検出、場所ごとの揺れの合計）。
#  答え：最後の W 回で一番多く選んだ手（漏れのある数え）。
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, HERE)
import s9, s10
from s9 import WindRoom, build_tables, goal_set, bfs, NA
from s10 import vi_disc, vi_deadline, episode_policy, settle


def settle_local(idx, pr, g, cfg, rng):
    NS = len(g); K = cfg['K']; gamma = cfg['gamma']; tau = cfg['tau_l']; W = cfg['W']; ar = np.arange(NS)
    w = np.zeros((K, NS), bool); w[:, g] = True; m = g.astype(float); m_slow = m.copy()
    a_prev = rng.integers(NA, size=NS); sw = np.ones(NS); cnt = np.zeros((NS, NA)); KT = K * tau
    t = 0; stopped = False
    while t < cfg['max_ticks']:
        Q = (pr * m[idx]).sum(-1)
        se = np.sqrt((Q * (1 - Q) + 1.0 / KT) / KT).mean(-1, keepdims=True)    # その場所の揺らぎの大きさ
        T = cfg['c'] * se
        z = (Q - Q.max(-1, keepdims=True)) / T; p_a = np.exp(z); p_a /= p_a.sum(-1, keepdims=True)
        u = rng.random((NS, 1)); a = np.minimum((u > p_a.cumsum(-1)).sum(-1), NA - 1)
        ii = idx[ar, a]; pp = pr[ar, a]
        p = gamma * (pp[None] * w[:, ii]).sum(-1)
        w = rng.random((K, NS)) < p; w[:, g] = True
        m += (w.mean(0) - m) / tau; m[g] = 1; m_slow += (m - m_slow) / (4 * tau)
        sw += ((a != a_prev).astype(float) - sw) / W; a_prev = a
        cnt *= (1 - 1.0 / W); cnt[ar, a] += 1
        t += 1
        if t >= cfg['min_ticks']:
            sem = np.sqrt((m * (1 - m) + 1.0 / KT) / KT)
            rat = (np.abs(m - m_slow) / sem)[~g]
            drift = rat.mean() if cfg['stop_q'] is None else np.quantile(rat, cfg['stop_q'])   # 中間の値がまだ動いているか（揺らぎの大きさで割る）。stop_q＝遅れている所も見る
            if (cfg['stop'] == 'drift' and drift < cfg['stop_drift']) or (cfg['stop'] == 'switch' and sw[~g].mean() < cfg['stop_frac']):
                stopped = True; break
    return m, cnt.argmax(-1), t, stopped


def settle_adapt(idx, pr, g, cfg, rng, s0=None):
    """平均をとる長さも場所ごとに伸び縮み：落ち着いている間は n_s を1ずつ伸ばす（揺らぎが減り温度が下がる＝冷える）、
    速い平均（長さ tau0）がゆっくりの平均から揺らぎの z 倍以上ずれたら n_s を tau0 に戻す（温め直す）。
    温度 T_s = c × その場所の揺らぎの大きさ（n_s で決まる）。ほぼ全部の場所で n_s が n_stop を超えたらネットワークが自分で止まる。"""
    NS = len(g); K = cfg['K']; gamma = cfg['gamma']; ar = np.arange(NS); tau0 = cfg['tau0']
    var = cfg.get('varK', False); Kb = K
    if var: K = Kb * cfg['Kmult']; Ks = np.full(NS, Kb); Kf = np.full(NS, float(Kb)); rows = np.arange(K)[:, None]; pbits = 0
    w = np.zeros((K, NS), bool); w[:, g] = True
    m = g.astype(float); mf = m.copy(); n = np.full(NS, float(tau0)); cnt = np.zeros((NS, NA))
    t = 0; stopped = False; last = 0
    fwd = cfg.get('fwd', False) and s0 is not None
    if fwd:   # スタートからの水：写しK個の歩き手が今の手で進み、ゴールに着くか（1-γ）の確率でスタートに戻る。通った回数の平均＝通りそうな所
        walk = np.full(K, s0); occ = np.zeros(NS); met = 0; trips = 0; succ = 0; cdf = np.cumsum(pr, -1); cdf[..., -1] = 1.0
    while t < cfg['max_ticks']:
        Q = (pr * m[idx]).sum(-1)
        Keff = (Ks if var else np.full(NS, K)).astype(float)[:, None]
        se = np.sqrt((Q * (1 - Q) + 1.0 / (Keff * n[:, None])) / (Keff * n[:, None])).mean(-1, keepdims=True)
        se_b = np.sqrt((Q * (1 - Q) + 1.0 / (Kb * n[:, None])) / (Kb * n[:, None])).mean(-1)   # 基本の写し数での揺らぎ（「意味のある変化」の物差し）
        if var:   # 写しの数＝（揺らぎ÷手の差）² に比例（差を z 個分の揺らぎで見分けるのに要る数）。上限 Kb×Kmult
            qs = np.sort(Q, -1); margin = np.maximum(qs[:, -1] - qs[:, -2], 1e-9)
            s1 = np.sqrt((qs[:, -1] * (1 - qs[:, -1]) + 1e-6) / n)            # 写し1個あたりの揺らぎ
            need = np.ceil((cfg['zK'] * s1 / margin) ** 2)
            need[need > K] = Kb                                       # 上限まで足しても見分けられない差＝同点とみなし、足さない
            Kf += (np.clip(need, Kb, K) - Kf) / tau0                  # 写しの数はゆっくり追いかける（急に増減させない）
            Ks = np.rint(Kf).astype(int); Ks[g] = Kb
        T = cfg['c'] * se
        z = (Q - Q.max(-1, keepdims=True)) / T; p_a = np.exp(z); p_a /= p_a.sum(-1, keepdims=True)
        u = rng.random((NS, 1)); a = np.minimum((u > p_a.cumsum(-1)).sum(-1), NA - 1)
        ii = idx[ar, a]; pp = pr[ar, a]
        p = gamma * (pp[None] * w[:, ii]).sum(-1)
        w = rng.random((K, NS)) < p; w[:, g] = True
        if var:
            act = rows < Ks[None]
            fill = rng.random((K, NS)) < m[None]                 # 使っていない写しは、その場所の平均で引いた1個のp-bitで埋める
            w = np.where(act, w, fill); w[:, g] = True
            x = (w * act).sum(0) / Ks; pbits += int(Ks.sum())
        else:
            x = w.mean(0)
        m += (x - m) / n; mf += (x - mf) / tau0; m[g] = 1; mf[g] = 1
        Kf_ = Ks.astype(float) if var else float(K)   # 写しを場所ごとに変える形（varK、本番では使わない）では実際の写し数で（12-08 査読の指摘）
        sem_f = np.sqrt((mf * (1 - mf) + 1.0 / (Kf_ * tau0)) / (Kf_ * tau0))
        zz = np.sqrt(2 * np.log(np.maximum(n, 2.0) * NS)) + cfg['z']   # 待った長さと場所の数に合わせて動く線（偶然の揺れで温め直さない）
        jump = np.abs(mf - m) > zz * sem_f
        n = np.where(jump, float(tau0), np.minimum(n + 1, cfg['n_max'])); m[jump] = mf[jump]
        W = np.minimum(n, cfg['W'])[:, None]
        cnt *= (1 - 1.0 / W); cnt[ar, a] += 1
        t += 1
        if fwd:
            aw = a[walk]; u2 = rng.random(K)
            j = np.minimum((u2[:, None] > cdf[walk, aw]).sum(-1), cdf.shape[-1] - 1)
            walk = idx[walk, aw, j]
            met += int(g[walk].sum()); endt = g[walk] | (rng.random(K) > gamma)
            trips += int(endt.sum()); succ += int(g[walk].sum())
            walk = np.where(endt, s0, walk)
            hit = np.bincount(walk, minlength=NS) / K
            occ += (hit - occ) / min(t + 1, cfg['occ_tau'])
        if cfg['stop_rule'] == 'decision':
            dec = cnt.argmax(-1)
            if t > 1:
                ch = (dec != dec_prev) & ~g
                Qn = (pr * m[idx]).sum(-1)
                gain = Qn[ar, dec] - Qn[ar, dec_prev]
                meaningful = ch & (np.abs(gain) > se_b)
                if fwd: meaningful &= occ >= cfg['occ_frac'] * occ.max()   # 通りそうな所（一番通る所に対する割合）だけ見る          # 手の差がその場所の揺らぎより大きい時だけ「動き」
                if meaningful.any():
                    last = t; trips = 0; succ = 0     # 手が変わったら、歩き手の着いた割合は数え直し
                    if fwd: walk[:] = s0              # 歩き手もスタートに戻す（古い手で途中まで進んだ分を数えない。12-08 外部査読の指摘）
            dec_prev = dec
        elif jump[~g].any(): last = t
        if cfg['stop_rule'] in ('ratio', 'decision'):
            if fwd and cfg.get('consist'):
                # 予想（ゴールからの水 m[s0]）と実際（スタートからの歩き手が着いた割合）が揺らぎの範囲で一致し、
                # その揺らぎが予想の値に対して十分小さい（rel 以下）までは止めない
                if trips == 0: continue
                r = succ / trips; hw = 2 * np.sqrt(max(r * (1 - r), 1.0 / trips) / trips)
                if not (hw <= cfg['rel'] * max(m[s0], 1e-9) and abs(r - m[s0]) <= hw): continue
            elif fwd and met < cfg['met_min'] * K: continue        # スタートの水がゴールに（写しの数の met_min 倍）着くまでは止めない＝二つの水が出会うまで
            if t >= cfg['min_ticks'] and (t - last) >= max(cfg['rho'] * last, 2 * tau0): stopped = True; break   # 静かな時間がそれまでの時間の rho 倍
        elif t >= cfg['min_ticks'] and (n[~g] >= cfg['n_stop']).mean() >= cfg['stop_all']: stopped = True; break
    if var: settle_adapt.pbits = pbits / max(t, 1)
    return m, cnt.argmax(-1), t, stopped


def eval_room(seed, net, cfg, n_q, n_rep):
    room = WindRoom(seed, cfg); T = build_tables(room, net, cfg)
    nidx, npr, nnd = T['nn']; tidx, tpr, _ = T['true']
    rng = np.random.default_rng(seed + 7); srng = np.random.default_rng(seed + 99)
    res = {k: [] for k in ('vi_disc', 'local')}; info = dict(ticks=[], stopped=[], agree=[], err=[], vi_it=[], L=[])
    nq = 0; tries = 0
    while nq < n_q and tries < 50 * n_q:
        tries += 1
        s0 = rng.integers(room.NS); gp = room.cells[rng.integers(room.NS)]; g = goal_set(room, gp)
        if g[s0]: continue
        L = bfs(room, s0, g)
        if L is None or L < cfg['min_L']: continue
        H = int(np.ceil(L * cfg['slack_mult'])) + cfg['slack_add']; nq += 1
        v, q, it = vi_disc(nidx, npr, g, cfg['gamma']); pol_vi = q.argmax(-1)
        m, pol, ticks, stopped = (settle_adapt(nidx, npr, g, cfg, srng, s0) if cfg.get('mode') == 'adapt' else settle_local(nidx, npr, g, cfg, srng))
        ok = q[np.arange(room.NS), pol] >= q.max(-1) - 1e-3 * np.maximum(q.max(-1), 1e-9) - 1e-6
        info['agree'].append(float(ok[~g].mean())); info['err'].append(float(np.abs(m - v)[~g].mean()))
        info['ticks'].append(ticks); info.setdefault('pbits', []).append(getattr(settle_adapt, 'pbits', 0)); info['stopped'].append(stopped); info['vi_it'].append(it); info['L'].append(L)
        for k, pol_ in (('vi_disc', pol_vi), ('local', pol)):
            res[k].append(np.mean([episode_policy(lambda s, l: int(pol_[s]), tidx, tpr, g, s0, H, np.random.default_rng(1000 * nq + r)) for r in range(n_rep)]))
    return dict(n_q=nq, NS=room.NS, success={k: float(np.mean(v)) for k, v in res.items()},
                agree_mean=float(np.mean(info['agree'])), err_mean=float(np.mean(info['err'])), ticks_mean=float(np.mean(info['ticks'])),
                ticks_max=int(np.max(info['ticks'])), ticks_median=float(np.median(info['ticks'])), ticks_all=info['ticks'], pbits_mean=float(np.mean(info.get('pbits', [0]))), stopped_frac=float(np.mean(info['stopped'])), vi_iters_mean=float(np.mean(info['vi_it'])),
                terms_vi_per_iter=int(nnd.sum()), L_mean=float(np.mean(info['L'])), per_problem={k: [float(x) for x in v] for k, v in res.items()})


CFG = dict(s10.CFG); CFG.update(K=8, tau_l=100, c=1.0, W=50, stop_frac=0.02, min_ticks=200, max_ticks=8000, stop='drift', stop_drift=1.0, stop_q=None, mode='local', tau0=20, z=0.0, n_max=2000, n_stop=400, stop_all=0.98, stop_rule='ratio', rho=1.0, fwd=False, occ_tau=500, occ_frac=0.05, met_min=4, varK=False, Kmult=8, zK=2.0, consist=False, rel=0.1)
SIZE = {16: dict(n=16, R=8, levels=[0.3, 0.7, 1.2, 1.8, 2.5, 3.2]), 24: dict(n=24), 32: dict(n=32)}

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--rooms', default='1'); ap.add_argument('--size', type=int, default=24)
    ap.add_argument('--nq', type=int, default=10); ap.add_argument('--rep', type=int, default=10); ap.add_argument('--out', default='s11_dev'); ap.add_argument('--set', default='')
    a = ap.parse_args(); cfg = dict(CFG); cfg.update(SIZE[a.size])
    if a.set: cfg.update(json.loads(a.set))
    if cfg.get('scale'):   # 町の広さ（一辺 n）に対する割合：水の減り 1/(2n)、写しの数 n/2
        cfg['gamma'] = 1 - 1 / (2 * cfg['n']); cfg['K'] = int(cfg['n'] * cfg.get('Kper', 0.5))
    os.makedirs(os.path.join(HERE, a.out), exist_ok=True)
    net = s9.train_nn(cfg, np.random.default_rng(0)); allr = {}
    for r in [int(x) for x in a.rooms.split(',')]:
        t0 = time.time(); o = eval_room(r, net, cfg, a.nq, a.rep); o['sec'] = time.time() - t0; allr[r] = o; print(r, json.dumps(o), flush=True)
    json.dump(dict(cfg=cfg, rooms=allr), open(os.path.join(HERE, a.out, 'result.json'), 'w'), indent=1)
