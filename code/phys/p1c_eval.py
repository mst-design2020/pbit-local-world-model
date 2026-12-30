"""P1c evaluation (plan v1.2 §4, §9, §10) on fresh landscapes 37-60. -> results/phys/p1c_eval.json"""
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'code/phys')
import p1world as pw, p1b, p1c
FR = json.load(open('results/phys/p1c_frozen.json'))
lams = (1e-2, 1e-3, 1e-4)
LG = (0.1, 0.3, 1, 3); NG = (1, 2, 4, 8, 16, 32, 64, 128)
KG = (1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8, 16); BG = (0.5, 0.75, 1, 1.25, 1.5); SG = (1, 3, 10, 30)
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
        f = pw.run_filters(W, S, lams); to = S['tau_obs']; Ww = FR['W'] * to
        def add(**kw): rows.append(dict(ls=ls, reg=reg, **kw))
        conf = []   # (variant, N, kappa, beta, L, s)  s=None fast pulse
        for v in ('C1', 'C2'):
            for L in LG:
                conf += [(v, N, 1.0, 1.0, L, None) for N in NG] + [(v, 'inf', 1.0, 1.0, L, None)]
        if reg == 'primary':
            for v in ('C1', 'C2'):
                conf += [(v, N, k, 1.0, 1.0, None) for k in KG for N in (64, 'inf')]
                conf += [(v, N, 1.0, b, 1.0, None) for b in BG for N in (64, 'inf')]
                conf += [(v, N, 1.0, 1.0, L, s) for L in LG for s in SG for N in (64, 'inf')]
        for v, N, k, b, L, s in dict.fromkeys(conf):
            inf = N == 'inf'
            R = p1c.run_C(W, S, 0 if inf else N, k, b, L * to, Ww, lams, 0 if inf else 5000 + ls, v,
                          inf=inf, instant=s is None, prate=s or 1.0)
            add(var=v, N=N, kappa=k, beta=b, L=L, s=s, **dg(R, f))
        for v in ('A1', 'A2'):
            for N in NG + ('inf',):
                inf = N == 'inf'
                R = p1b.run_A1_A2(W, S, 0 if inf else N, 1.0, 1.0, lams, 0 if inf else 5000 + ls, v, inf=inf)
                add(var=v, N=N, kappa=1.0, beta=1.0, L=None, s=None, **dg(R, f))
        # cut-pulse fractions and latch statistics (descriptive)
        gaps = S['dts'][1:]
        add(var='stats', cut={str(s): {str(L): float(np.mean(gaps < L * to / s)) for L in LG} for s in SG},
            tau_over_tauobs_q=[float(x) for x in np.quantile(gaps / to, [0.05, 0.25, 0.5, 0.75, 0.95])])
    print('done', ls, flush=True)
    return rows

if __name__ == '__main__':
    with Pool(4) as pool:
        rows = sum(pool.map(one, range(37, 61)), [])
    json.dump(rows, open('results/phys/p1c_eval.json', 'w'), indent=0)
