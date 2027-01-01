# tama_forms の試験：(1) 局所の形の厳密な読み出し（物ごとに分けた計算）が、全結合と同じ全部数え上げと一致、
# (2) exact_dense が素直な全部数え上げと一致、(3) 重み共有の写しが学習後も一致、つなぎ方の印の外が 0 のまま、
# (4) パラメータ数、(5) C+k・B′・A′ のパラメータ数の合い方。
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tama_forms import *
from exact_bm import softplus
ok = True; rng = np.random.default_rng(0)

def naive(net, w, v0, targets):
    P = net.P; L = P['L'] * net.Lmask; vc = v0.copy()
    for g in targets: vc[OFFT[g]:OFFT[g + 1]] = 0
    sc = []; keys = list(itertools.product(range(3), repeat=len(targets)))
    for c in keys:
        v = vc.copy()
        for g, x in zip(targets, c): v[OFFT[g] + x] = 1
        sc.append(v @ (w @ P['B'] + P['bv']) + 0.5 * v @ L @ v + softplus(w @ P['Ww'] + P['bh'] + v @ P['Wv']).sum())
    sc = np.array(sc); p = np.exp(sc - sc.max()); p /= p.sum(); return dict(zip(keys, p))

def rand_q(rng, ntgt):
    w = (rng.random(NW) < .3) * 1.; v = np.zeros(NVT)
    for g in range(NGT): v[OFFT[g] + rng.integers(G[g])] = 1
    tgt = sorted(rng.permutation(NB)[:ntgt].tolist()); return w, v, tgt

for form in ['B', 'C', 'D2']:
    net = make_net(form, rng, Hb=6)
    for k in net.P: net.P[k] = net.P[k] + rng.normal(0, .4, net.P[k].shape) * net.Mk[k]
    net.P['L'] = (net.P['L'] + net.P['L'].T) / 2
    if net.tie:
        for k, tgt, src in net.ties: net.P[k][tgt] = net.P[k][src]
    for ntgt in [1, 2]:
        w, v, tgt = rand_q(rng, ntgt); targets = [g for b in tgt for g in TGT[b]]
        full = naive(net, w, v, targets); cands = list(full.keys())[:50]
        ps = exact_struct(net, w, v, tgt, cands); pd = exact_dense(net, w, v, targets, cands)
        e1 = max(abs(ps[c] - full[c]) for c in cands); e2 = max(abs(pd[c] - full[c]) for c in cands)
        print(f'{form} tgt{tgt} struct err {e1:.1e} dense err {e2:.1e}'); ok &= e1 < 1e-9 and e2 < 1e-9
# 学習後の共有と印
W = (rng.random((200, NW)) < .3) * 1.; V = np.zeros((200, NVT))
for g in range(NGT): V[np.arange(200), OFFT[g] + rng.integers(G[g], size=200)] = 1
for form in ['B', 'C', 'D1']:
    net = make_net(form, rng, Hb=8)
    for _ in range(5): net.step(net.grad(W[:100], V[:100], random_mask(rng, 100, NGT, .5), 3), 0.01)
    out_mask = max(float(np.abs(net.P[k] * (1 - net.Mk[k])).max()) for k in net.P)
    tie_err = max([float(np.abs(net.P[k][t] - net.P[k][s_]).max()) for k, t, s_ in net.ties] or [0])
    print(f'{form} 印の外の最大 {out_mask:.1e} 共有の差 {tie_err:.1e} params {net.nparams()}'); ok &= out_mask == 0 and tie_err < 1e-12
pc = struct_params(HB, 0, True); print('C params', pc, 'B', struct_params(HB, 0, False))
for f in ['Ap', 'Bp', 'C1', 'C2', 'C4', 'D1', 'D2', 'D4']:
    n = make_net(f, rng); print(f, 'H', n.H, 'params', n.nparams() if hasattr(n, 'Mk') else dense_params(n.H))
print('A params', dense_params(256))
print('ALL OK' if ok else 'FAIL')
# 追加：物3個を全部聞く問い（クランプ0個）と D4 で、exact_struct と exact_dense（上で全部数え上げと一致を確かめた）を比べる
ok2 = True
for form in ['C', 'D4']:
    net = make_net(form, rng, Hb=4)
    for k in net.P: net.P[k] = net.P[k] + rng.normal(0, .4, net.P[k].shape) * net.Mk[k]
    net.P['L'] = (net.P['L'] + net.P['L'].T) / 2
    for k, tgt, src in net.ties: net.P[k][tgt] = net.P[k][src]
    w, v, _ = rand_q(rng, 3); tgt = [0, 1, 2]; targets = [g for b in tgt for g in TGT[b]]
    cands = [tuple(rng.integers(3, size=12)) for _ in range(40)]
    ps = exact_struct(net, w, v, tgt, cands); pd = exact_dense(net, w, v, targets, cands)
    e = max(abs(ps[c] - pd[c]) for c in cands) / max(pd[c] for c in cands); print(f'{form} 3物 相対誤差 {e:.1e}'); ok2 &= e < 1e-8
print('EXTRA OK' if ok2 else 'EXTRA FAIL')
