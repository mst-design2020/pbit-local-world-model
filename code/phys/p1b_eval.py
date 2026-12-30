"""P1b stage A, step 2 (plan v2.1 §8-9): T1/T2 on fresh landscapes 13-36 with the frozen readout.
Usage: python3 code/phys/p1b_eval.py  -> results/phys/p1b_eval.json"""
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'code/phys')
import p1world as pw, p1b
FR = json.load(open('results/phys/p1b_frozen.json'))
lams = (1e-2, 1e-3, 1e-4)
NG = (1, 2, 4, 8, 16, 32, 64, 128); KG = (1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8, 16); BG = (0.5, 0.75, 1, 1.25, 1.5)
REG = {'primary': dict(obs_per_tauw=10, sigma=0.1), 'secondary': dict(obs_per_tauw=3, sigma=0.1)}
NOBS, BURN = 1000, 100

def dg(L, f):
    out = {}
    for l in lams:
        mM = f['CEIL_M'][l][BURN:].mean(); G = f['FLOOR'][l][BURN:].mean() - mM
        for r in L: out[f'{r}_{l}'] = float((L[r][l][BURN:].mean() - mM) / G)
    return out

def one(ls):
    rows = []
    for reg in REG:
        P = dict(pw.DEFAULTS); P['regimes'] = {'r': REG[reg]}
        W = pw.World(ls, P); S = W.simulate(NOBS, 'r', np.random.default_rng(1000 + ls))
        f = pw.run_filters(W, S, lams); to = S['tau_obs']
        d, Ww = FR['delta'] * to, FR['W'] * to
        tmix = 1 / np.sort(-p1b.Expm(p1b.gen_from_energy(W.F, 1 / W.M), W.F).lam)[1]
        def add(**kw): rows.append(dict(ls=ls, reg=reg, tau_mix=float(tmix), tau_obs=float(to), **kw))
        conf = [(N, 1.0, 1.0, None) for N in NG]
        if reg == 'primary':
            conf += [(64, k, 1.0, None) for k in KG] + [(64, k, 1.0, 1.0) for k in KG] + [(64, 1.0, b, None) for b in BG]
        conf = list(dict.fromkeys(conf))
        for N, k, b, kp in conf:
            L = p1b.run_A1p(W, S, N, k, b, d, Ww, lams, 5000 + ls, kappa_pulse=kp)
            add(var='A1p', N=N, kappa=k, beta=b, kpulse=kp, **dg(L, f))
        for k, b, kp in dict.fromkeys((c[1], c[2], c[3]) for c in conf):
            kt = []
            L = p1b.run_A1p(W, S, 0, k, b, d, Ww, lams, 0, inf=True, kappa_pulse=kp, ktv=kt)
            add(var='A1p', N='inf', kappa=k, beta=b, kpulse=kp, ktv=float(np.mean(kt[BURN:])), sat=float(k * d / tmix), **dg(L, f))
        for v in ('A1', 'A2'):
            for N, k, b, kp in conf:
                if kp is not None: continue
                L = p1b.run_A1_A2(W, S, N, k, b, lams, 5000 + ls, v)
                add(var=v, N=N, kappa=k, beta=b, kpulse=None, **dg(L, f))
            for k, b in dict.fromkeys((c[1], c[2]) for c in conf if c[3] is None):
                L = p1b.run_A1_A2(W, S, 0, k, b, lams, 0, v, inf=True)
                add(var=v, N='inf', kappa=k, beta=b, kpulse=None, **dg(L, f))
    print('done', ls, flush=True)
    return rows

if __name__ == '__main__':
    with Pool(4) as pool:
        rows = sum(pool.map(one, range(13, 37)), [])
    json.dump(rows, open('results/phys/p1b_eval.json', 'w'), indent=0)
