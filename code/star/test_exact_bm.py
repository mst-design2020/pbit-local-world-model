# ExactBM の試験：(1) 小さなモデルで、隠れも含めて全部数えた条件付き分布と cond_exact が一致、
# (2) grad_exact が数値微分（loglik の差分）と一致。掛け算項あり・なし、free の組のいくつかの選び方で。
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact_bm import ExactBM, lateral_mask, all_pairs, configs
from anydir import GROUPS, OFF, NG, NVIS

def brute_cond(net, W, V, free):
    """隠れ h（H 個、全 2^H 通り）と free の組を全部数えたエネルギーから条件付き分布を出す。"""
    P = net.P; H = net.H; L = P['L'] * net.Lmask; Cf = configs(free); out = []
    hs = np.array(list(itertools.product([0, 1], repeat=H)), float)
    for i in range(len(W)):
        Vc = V[i].copy()
        for g in free: Vc[OFF[g]:OFF[g + 1]] = 0
        lw = []
        for c in Cf:
            v = Vc + c; e = v @ (W[i] @ P['B'] + P['bv']) + 0.5 * v @ L @ v
            inp = W[i] @ P['Ww'] + P['bh'] + v @ P['Wv']
            if net.F: inp = inp + ((W[i] @ P['A']) * (v @ P['Bv'])) @ P['C'].T
            lw.append(np.logaddexp.reduce(e + hs @ inp))
        lw = np.array(lw); out.append(np.exp(lw - np.logaddexp.reduce(lw)))
    return np.array(out)

def rand_data(rng, m):
    W = (rng.random((m, 9)) < .3) * 1.; V = np.zeros((m, NVIS))
    for g in range(NG): V[np.arange(m), OFF[g] + rng.integers(GROUPS[g], size=m)] = 1
    return W, V

ok = True
rng = np.random.default_rng(0)
for F in [0, 3]:
    net = ExactBM(4, rng, lateral_mask(all_pairs(range(NG))), F=F, chunk=7)
    for k in net.P: net.P[k] = rng.normal(0, .5, net.P[k].shape)
    net.P['L'] = (net.P['L'] + net.P['L'].T) / 2
    W, V = rand_data(rng, 3)
    for free in [[3, 4, 5, 6], [0, 2], [1]]:
        e = np.abs(net.cond_exact(W, V, free) - brute_cond(net, W, V, free)).max()
        print(f'F={F} free={free} cond max err {e:.2e}'); ok &= e < 1e-10
        g = net.grad_exact(W, V, free); eps = 1e-6; worst = 0
        for k in net.P:
            for _ in range(6):
                idx = tuple(rng.integers(n) for n in net.P[k].shape)
                if k == 'L' and net.Lmask[idx] == 0: continue
                old = net.P[k][idx].copy()
                def setv(x):
                    net.P[k][idx] = x
                    if k == 'L': net.P[k][idx[::-1]] = x
                setv(old + eps); lp = net.loglik(W, V, free); setv(old - eps); lm = net.loglik(W, V, free); setv(old)
                num = (lp - lm) / (2 * eps); worst = max(worst, abs(num - g[k][idx]) / (1e-6 + abs(num) + abs(g[k][idx])))
        print(f'   grad worst rel err {worst:.2e}'); ok &= worst < 1e-5
print('ALL OK' if ok else 'FAIL')
