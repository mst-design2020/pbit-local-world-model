# ★段0-2：物3個（s5 の世界）で、形を変えたボルツマンマシンを比べる。計画 plans/star/PLAN_star_s0_detail_v0_4_ja.md §3。C+2 は C+1 と同じ形（局所の隠れ1個の方が全体の隠れ1個よりパラメータが多い）になるので流さない。
# 使い方：python3 tama_forms.py <マップの種> <学習のシード> <形> <出力フォルダ> [repro=1]
# 形：A（s5 の全結合の再現）、Ap（A と自由パラメータ数を C に合わせた全結合）、B、Bp、C、C1 C2 C4（C+k）、D1 D2 D4
# どの形も、s5 と同じ1つのボルツマンマシン（tama.AnyNet）に、つなぎ方の印（mask）と重み共有（tie）を入れたもの。
# 学び方は全部 s5 と同じ CD 型（K=60、負相はデータから、行ごとに半々でクランプ）。読み出しは全部厳密（§3）。
# データ・試験の問いは tama.py と同じ乱数の並び（同じ種なら s5 と同じ）。学習は学習のシードの系列、repro=1 の時だけ
# A を tama.py と同じ乱数の続きで学ぶ（保存された重みとの一致を確かめるため）。
import os, sys, json, time, itertools, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', 'followup'))
from e22_core import softmax, sig, NA
from big import BigRoom
import tama
from tama import layout, World, encode, outcome, true_dist, tv, AnyNet, MaskMLP, random_mask
from exact_bm import softplus
from pt_fixedwidth import sample_pt_fw

NB = 3; G, NAMES = layout(NB); NGT = len(G); OFFT = np.concatenate([[0], np.cumsum(G)]); NVT = int(OFFT[-1]); NW = 9 * NB
ACT = 0; BALL = [[1 + 6 * b + k for k in range(6)] for b in range(NB)]           # 物ごとの組（速さx 速さy ずれx ずれy 次の速さx 次の速さy）
TGT = [[1 + 6 * b + k for k in range(2, 6)] for b in range(NB)]                 # 物ごとの、問いで聞く組
CFG = dict(tama.CFG); CFG.update(K=60)          # s5 本番（results/followup/tama/seed1.json の cfg）


def cols(groups):
    return np.concatenate([np.arange(OFFT[g], OFFT[g + 1]) for g in groups])


class StructNet(AnyNet):
    """AnyNet に、つなぎ方の印と重み共有を入れたもの。
    局所の隠れ：物 b の隠れの塊（Hb 個）は、物 b の周り3×3・物 b の組・行動だけにつながる。
    横の結合：物 b の組どうしと、行動 ↔ 物 b の組だけ。物の間はつながない。
    全体の隠れ（Hg 個）：全部の物の組と行動につながる（周り3×3 にはつながない）。
    tie=True：物の間で同じ位置の重みを共有（全体の隠れから各物への重みも共有）。"""
    def __init__(s, Hb, Hg, tie, rng):
        s.Hb, s.Hg, s.tie = Hb, Hg, tie; H = NB * Hb + Hg
        super().__init__(G, NW, H, rng, 'data', 20)
        Mk = {k: np.zeros_like(v) for k, v in s.P.items()}
        ca = cols([ACT])
        for b in range(NB):
            hb = np.arange(b * Hb, (b + 1) * Hb); wr = np.arange(9 * b, 9 * b + 9); cb = cols(BALL[b])
            Mk['Ww'][np.ix_(wr, hb)] = 1; Mk['Wv'][np.ix_(np.r_[cb, ca], hb)] = 1; Mk['bh'][hb] = 1
            Mk['B'][np.ix_(wr, np.r_[cb, ca])] = 1
            for gi in BALL[b] + [ACT]:
                for gj in BALL[b] + [ACT]:
                    if gi != gj: Mk['L'][np.ix_(cols([gi]), cols([gj]))] = 1
        hg = np.arange(NB * Hb, NB * Hb + Hg)
        if Hg:
            Mk['Wv'][np.ix_(np.arange(NVT), hg)] = 1; Mk['bh'][hg] = 1
        Mk['bv'][:] = 1
        s.Mk = Mk; s.Lmask = Mk['L'].copy()
        for k in s.P: s.P[k] = s.P[k] * Mk[k]
        # 共有の対応：物 b のパラメータの位置 → 物 0 の位置
        s.ties = []
        if tie:
            for b in range(1, NB):
                hb = np.arange(b * Hb, (b + 1) * Hb); h0 = np.arange(Hb)
                cb, c0 = cols(BALL[b]), cols(BALL[0]); wr, w0 = np.arange(9 * b, 9 * b + 9), np.arange(9)
                s.ties += [('Ww', np.ix_(wr, hb), np.ix_(w0, h0)), ('Wv', np.ix_(cb, hb), np.ix_(c0, h0)),
                           ('Wv', np.ix_(ca, hb), np.ix_(ca, h0)), ('bh', hb, h0),
                           ('B', np.ix_(wr, cb), np.ix_(w0, c0)), ('B', np.ix_(wr, ca), np.ix_(w0, ca)),
                           ('bv', cb, c0), ('L', np.ix_(cb, cb), np.ix_(c0, c0)), ('L', np.ix_(ca, cb), np.ix_(ca, c0)),
                           ('L', np.ix_(cb, ca), np.ix_(c0, ca))]
                if Hg: s.ties.append(('Wv', np.ix_(cb, hg), np.ix_(c0, hg)))
            for k, tgt, src in s.ties: s.P[k][tgt] = s.P[k][src]       # 初期値もそろえる

    def _project(s, g):
        g = {k: v * s.Mk[k] for k, v in g.items()}
        if s.tie:   # 共有するパラメータの勾配＝写しの勾配の和（全部の写しに同じ値を入れる）
            acc = {}
            for k, tgt, src in s.ties:
                key = (k, str(src)); acc.setdefault(key, [k, src, g[k][src].copy(), []])
                acc[key][2] = acc[key][2] + g[k][tgt]; acc[key][3].append(tgt)
            for k, src, tot, tgts in acc.values():
                g[k][src] = tot
                for t in tgts: g[k][t] = tot
        return g

    def grad(s, W, V0, freeM, K):
        return s._project(super().grad(W, V0, freeM, K))

    def nparams(s):
        n = 0
        for k, v in s.P.items():
            m = s.Mk[k]; cnt = int(m.sum()) if k != 'L' else int(m.sum() // 2)
            n += cnt
        if s.tie:   # 写しの分を引く
            seen = set()
            for k, tgt, src in s.ties:
                c = int(s.Mk[k][tgt].sum()); n -= (c // 2 if k == 'L' else c)
        return n


def dense_params(H):
    Lm = np.ones((NVT, NVT))
    for g in range(NGT): Lm[OFFT[g]:OFFT[g + 1], OFFT[g]:OFFT[g + 1]] = 0
    return NW * H + NVT * H + NW * NVT + NVT + H + int(Lm.sum() // 2)


def struct_params(Hb, Hg, tie):
    return StructNet(Hb, Hg, tie, np.random.default_rng(0)).nparams()


def solve_H(fn, target, lo=1, hi=4096):
    """fn(H) が target に一番近い H"""
    best = min(range(lo, hi + 1), key=lambda h: abs(fn(h) - target)) if hi - lo < 64 else None
    if best is not None: return best
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fn(mid) < target: lo = mid
        else: hi = mid
    return lo if abs(fn(lo) - target) <= abs(fn(hi) - target) else hi


HB = 128   # 計画：H_b は s4 と同じ 128（512 に替える規則は段0-1 の容量の確かめ、開発用マップで）


def make_net(form, rng, Hb=HB):
    if form == 'A': return AnyNet(G, NW, CFG['H'], rng, 'data', 20)
    if form == 'Ap': return AnyNet(G, NW, solve_H(dense_params, struct_params(Hb, 0, True)), rng, 'data', 20)
    if form == 'B': return StructNet(Hb, 0, False, rng)
    if form == 'Bp':
        pc = struct_params(Hb, 0, True); return StructNet(solve_H(lambda h: struct_params(h, 0, False), pc, 1, Hb), 0, False, rng)
    if form == 'C': return StructNet(Hb, 0, True, rng)
    if form[0] == 'D': return StructNet(Hb, int(form[1]), True, rng)
    if form[0] == 'C' and len(form) == 2:     # C+k：D_k と同じパラメータ数まで局所の隠れを増やす
        pd = struct_params(Hb, int(form[1]), True)
        return StructNet(solve_H(lambda h: struct_params(h, 0, True), pd, Hb, Hb + 64), 0, True, rng)
    raise ValueError(form)


# ---- 厳密な読み出し（行動はいつもクランプ。聞く組は物ごとの4組）----
def exact_dense(net, w, v0, targets, cands, chunk=4096):
    """全結合：聞く組の組み合わせを全部数える。返す：候補ごとの割合と 'other'"""
    P = net.P; vc = v0.copy()
    for g in targets: vc[OFFT[g]:OFFT[g + 1]] = 0
    nt = len(targets); idx = np.array(list(itertools.product(range(3), repeat=nt)), np.int8)
    hc = w @ P['Ww'] + P['bh'] + vc @ P['Wv']; vb = w @ P['B'] + P['bv']; L = P['L'] * net.Lmask
    cidx = np.array([[OFFT[g] + j for j in range(3)] for g in targets])
    lin = (vb + L @ vc)[cidx]                                   # (nt, 3)
    Wsub = P['Wv'][cidx.reshape(-1)].reshape(nt, 3, -1)         # (nt, 3, H)
    Lsub = L[np.ix_(cidx.reshape(-1), cidx.reshape(-1))].reshape(nt, 3, nt, 3)
    sc = np.empty(len(idx))
    for i in range(0, len(idx), chunk):
        I = idx[i:i + chunk]; ar = np.arange(nt)
        act = hc + Wsub[ar[None, :], I].sum(1)
        quad = 0.5 * Lsub[ar[None, :, None], I[:, :, None], ar[None, None, :], I[:, None, :]].sum((1, 2))
        sc[i:i + chunk] = lin[ar[None, :], I].sum(1) + quad + softplus(act).sum(1)
    sc -= sc.max(); p = np.exp(sc); p /= p.sum()
    base = np.array([3 ** (nt - 1 - t) for t in range(nt)])
    out = {c: float(p[int(np.dot(c, base))]) for c in cands}
    out['other'] = max(0.0, 1 - sum(out.values()))
    return out


def exact_struct(net, w, v0, tgt_balls, cands):
    """局所の形（B・C 系・D）：行動をクランプしているので、全体の隠れ z（2^Hg 通り）を決めれば物ごとに分かれる。"""
    P = net.P; Hb, Hg = net.Hb, net.Hg; L = P['L'] * net.Lmask; vc = v0.copy()
    for b in tgt_balls:
        for g in TGT[b]: vc[OFFT[g]:OFFT[g + 1]] = 0
    vb = w @ P['B'] + P['bv']; idx81 = np.array(list(itertools.product(range(3), repeat=4)), np.int8)
    hg = np.arange(NB * Hb, NB * Hb + Hg); ug0 = P['bh'][hg] + vc @ P['Wv'][:, hg]     # 全体の隠れへの入力（クランプ側）
    zs = np.array(list(itertools.product([0, 1], repeat=Hg)), float) if Hg else np.zeros((1, 0))
    per = []   # 物ごと：(81,) の局所スコアと (81, Hg) の全体の隠れへの寄与
    for b in tgt_balls:
        hb = np.arange(b * Hb, (b + 1) * Hb); cidx = np.array([[OFFT[g] + j for j in range(3)] for g in TGT[b]])
        Cf = np.zeros((81, NVT)); ar = np.arange(81)
        for t in range(4): Cf[ar, cidx[t][idx81[:, t]]] = 1
        act = P['bh'][hb] + w @ P['Ww'][:, hb] + vc @ P['Wv'][:, hb] + Cf @ P['Wv'][:, hb]
        s_ = Cf @ (vb + L @ vc) + 0.5 * np.einsum('ki,ij,kj->k', Cf, L, Cf) + softplus(act).sum(1)
        per.append((s_, Cf @ P['Wv'][:, hg] if Hg else np.zeros((81, 0))))
    # 候補ごとの対数の重み：log Σ_z exp(z·ug0 + Σ_b [s_b(c_b) + z·g_b(c_b)]) − log 分配関数
    def logsum_z(terms):   # terms: (n, nz)
        mx = terms.max(1, keepdims=True); return (mx[:, 0] + np.log(np.exp(terms - mx).sum(1)))
    zu = zs @ ug0                                                  # (nz,)
    # 分配関数：Σ_z exp(zu) Π_b Σ_c exp(s_b(c) + z·g_b(c))
    logZ_b = [np.logaddexp.reduce(s_[:, None] + g_ @ zs.T, axis=0) for s_, g_ in per]   # 各 (nz,)
    logZ = np.logaddexp.reduce(zu + np.sum(logZ_b, 0))
    base = np.array([27, 9, 3, 1]); out = {}
    if cands:
        C = np.array(cands, int).reshape(len(cands), len(tgt_balls), 4); tot = np.tile(zu, (len(cands), 1))
        for j, (s_, g_) in enumerate(per):
            k = C[:, j] @ base; tot = tot + s_[k][:, None] + g_[k] @ zs.T
        lp = logsum_z(tot) - logZ
        out = {c: float(np.exp(l)) for c, l in zip(cands, lp)}
    out['other'] = max(0.0, 1 - sum(out.values()))
    return out


# ---- データ・問い（tama.py と同じ乱数の並び）----
def build(seed, cfg):
    rng = np.random.default_rng(seed); Ws, Vs = [], []
    for _ in range(cfg['n_rooms']):
        room = BigRoom(8, rng); w = World(room, cfg, rng); W_, V_ = encode(room, w.rollout(cfg['steps_per_room']), G); Ws.append(W_); Vs.append(V_)
    W = np.concatenate(Ws); V = np.concatenate(Vs)
    tr = np.random.default_rng(seed + 10 ** 6); rows = []
    for ri in range(cfg['test_rooms']):
        room = BigRoom(8, tr); w = World(room, cfg, tr); X = w.rollout(cfg['test_steps'])
        for (balls, a, b2) in X:
            if a == 0: continue
            k = int(tr.integers(cfg['NB'])); perm = tr.permutation(cfg['NB']); obs, tgt = sorted(perm[:k]), sorted(perm[k:])
            rows.append((room, w, balls, a, b2, obs, tgt, ri))
    sel = tr.choice(len(rows), min(cfg['n_eval'], len(rows)), replace=False); rows = [rows[i] for i in sel]
    Q = []
    for (room, w, balls, a, b2, obs, tgt, ri) in rows:
        wi, vi = encode(room, [(balls, a, b2)], G)
        T = true_dist(w, balls, a, obs, [outcome(room, *balls[b], *b2[b]) for b in obs], tgt)
        Q.append(dict(w=wi[0], v=vi[0], obs=[int(x) for x in obs], tgt=[int(x) for x in tgt], room=ri, T=T))
    return rng, W, V, Q


def train(net, W, V, cfg, rng, log):
    for e in range(cfg['epochs']):
        perm = rng.permutation(len(W))
        for i in range(0, len(W), 100):
            b = perm[i:i + 100]
            net.step(net.grad(W[b], V[b], random_mask(rng, len(b), NGT, cfg['p_clamp']), cfg['K']), cfg['lr'])
        log(f'  {e + 1}/{cfg["epochs"]}')
    return net


def predict(net, form, q):
    cands = list(q['T'].keys())
    if form in ('A', 'Ap'):
        return exact_dense(net, q['w'], q['v'], [g for b in q['tgt'] for g in TGT[b]], cands)
    return exact_struct(net, q['w'], q['v'], q['tgt'], cands)


def main(seed, tseed, form, out, repro=False, pt_side=False, hb=HB):
    log = lambda *a: print(*a, flush=True); cfg = dict(CFG); t0 = time.time()
    if os.environ.get('STAR_SMOKE'):
        cfg.update(steps_per_room=1000, epochs=1, test_steps=100, n_eval=40)
    drng, W, V, Q = build(seed, cfg)
    trng = drng if repro else np.random.default_rng([seed, tseed, 31])
    if form == 'MLP':
        return run_mlp(seed, tseed, cfg, W, V, Q, trng, out, t0, log)
    net = make_net(form, trng, hb); train(net, W, V, cfg, trng, lambda *a: None)
    res = dict(seed=seed, train_seed=tseed, form=form, repro=repro, cfg=cfg, hb=hb, sec={'train': time.time() - t0},
               H=int(net.H), params=int(net.nparams() if hasattr(net, 'Mk') else dense_params(net.H)))
    if repro and form == 'A':
        os.makedirs(out, exist_ok=True); np.savez(f'{out}/A_params_seed{seed}.npz', **net.P)
    t1 = time.time(); rows = []
    for q in Q:
        p = predict(net, form, q)
        rows.append(dict(k=len(q['obs']), room=q['room'], tv=tv(p, q['T'])))
    res['sec']['readout'] = time.time() - t1; res['rows'] = rows
    res['summary'] = {str(k): float(np.mean([r['tv'] for r in rows if r['k'] == k])) for k in range(NB)}
    if pt_side and form in ('A', 'Ap'):     # 記録だけ：s5 と同じ読み出し（温度の入れ替えつき）と固定幅の停止
        net.rng = np.random.default_rng([seed, tseed, 47]); t1 = time.time(); side = []
        groups = {}
        for i, q in enumerate(Q): groups.setdefault(tuple(q['tgt']), []).append(i)
        for tgt, idx in groups.items():
            targets = [g for b in tgt for g in TGT[b]]; Wt = np.array([Q[i]['w'] for i in idx]); Vt = np.array([Q[i]['v'] for i in idx])
            F = np.zeros((len(idx), NGT), bool); F[:, targets] = True
            cands = [list(Q[i]['T'].keys()) for i in idx]
            p1, _, hw1 = sample_pt_fw(net, Wt, Vt, F, cfg, targets, cands, fixed=1000)
            pf, stop, hwf = sample_pt_fw(net, Wt, Vt, F, cfg, targets, cands)
            for j, i in enumerate(idx):
                side.append(dict(i=i, k=len(Q[i]['obs']), tv1000=tv(p1[j], Q[i]['T']), hw1000=float(hw1[j]),
                                 tv_fw=tv(pf[j], Q[i]['T']), stop=int(stop[j]), hw_fw=float(hwf[j]), tv_exact=rows[i]['tv']))
        res['pt_side'] = side; res['sec']['pt_side'] = time.time() - t1
    res['sec']['total'] = time.time() - t0
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f'{out}/{form}_m{seed}_t{tseed}{"_repro" if repro else ""}.json', 'w'), ensure_ascii=False)
    log(form, seed, tseed, res['H'], res['params'], {k: round(v, 4) for k, v in res['summary'].items()}, f"{res['sec']['total']:.0f}s")
    return res


def run_mlp(seed, tseed, cfg, W, V, Q, rng, out, t0, log):
    """比べる相手：マスク入力の単一の MLP（tama.MaskMLP、s5 と同じ設定）と、その「掛ける」版・「1変数ずつ」版"""
    mm = MaskMLP(G, NW, cfg['mlp_hidden'], rng)
    for e in range(cfg['mlp_epochs']):
        perm = rng.permutation(len(W))
        for i in range(0, len(W), 100):
            b = perm[i:i + 100]; mm.fit_batch(W[b], V[b], random_mask(rng, len(b), NGT, cfg['p_clamp']))
    rows = []
    for q in Q:
        targets = [g for b in q['tgt'] for g in TGT[b]]; F = np.zeros((1, NGT), bool); F[0, targets] = True
        w1, v1 = q['w'][None], q['v'][None]; cand = list(q['T'].keys())
        ps = mm.probs(w1, v1, F)
        pr = {c: float(np.prod([ps[g][0, v] for g, v in zip(targets, c)])) for c in cand}; pr['other'] = max(0.0, 1 - sum(pr.values()))
        pc = {}
        for c in cand:
            Vc = v1.copy(); Fc = F.copy(); p = 1.0
            for g, v in zip(targets, c):
                p *= float(mm.probs(w1, Vc, Fc)[g][0, v]); Vc[0, OFFT[g]:OFFT[g + 1]] = np.eye(G[g])[v]; Fc[0, g] = False
            pc[c] = p
        pc['other'] = max(0.0, 1 - sum(pc.values()))
        rows.append(dict(k=len(q['obs']), room=q['room'], tv_product=tv(pr, q['T']), tv_chain=tv(pc, q['T'])))
    res = dict(seed=seed, train_seed=tseed, form='MLP', cfg=cfg, rows=rows, sec={'total': time.time() - t0},
               summary={n: {str(k): float(np.mean([r[n] for r in rows if r['k'] == k])) for k in range(NB)} for n in ['tv_product', 'tv_chain']})
    os.makedirs(out, exist_ok=True); json.dump(res, open(f'{out}/MLP_m{seed}_t{tseed}.json', 'w'), ensure_ascii=False)
    log('MLP', seed, tseed, res['summary'], f"{res['sec']['total']:.0f}s")
    return res


if __name__ == '__main__':
    a = sys.argv
    hb = [int(x[3:]) for x in a[5:] if x.startswith('hb=')]
    main(int(a[1]), int(a[2]), a[3], a[4], 'repro=1' in a[5:], 'pt=1' in a[5:], hb[0] if hb else HB)
