"""P4a part B (plan v4.4 section 5): bootstrap particle filter A2b with a histogram readout.
Propagation: each particle draws its next cell from the free transition law over the gap (exactly the law a
simulated chain would follow); readout: histogram of the propagated particles (before the observation is
used), smoothed with lambda; then likelihood weights and multinomial resampling.
lambda per N is chosen on development landscapes 7-12 (lowest median Delta/G), then frozen and applied to
landscapes 61-84 (primary regime, same worlds and observation streams as P1d).
-> results/phys/p4a_a2.json"""
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'code/phys')
import p1world as pw
from p1b import gen_from_energy, Expm, smooth
import p1d_eval as ev

NG = (8, 16, 32, 64, 128, 256, 512, 1024)


def run_A2b(W, S, N, lams, seed):
    M = W.M; Ef = W.F
    Ex = Expm(gen_from_energy(Ef, 1.0 / M), Ef)
    rng = np.random.default_rng(seed)
    n = len(S['t']); cells = S['cells']
    L = {'R1': {l: np.empty(n) for l in lams}}
    x = rng.choice(M, size=N, p=W.pi_c)
    for k in range(n):
        K = Ex.mat(S['dts'][k])
        cum = np.cumsum(K[x], 1); u = rng.random(N)[:, None]
        x = np.minimum((u > cum).sum(1), M - 1)
        q = np.bincount(x, minlength=M) / N
        for l in lams:
            L['R1'][l][k] = -np.log(smooth(q, l)[cells[k]])
        w = W.coarse_lik(S['y'][k], S['sigma'])[x]
        x = rng.choice(x, size=N, p=w / w.sum())
    return L


def one(job):
    ls, N = job
    P = dict(pw.DEFAULTS); P['regimes'] = {'r': ev.REG['primary']}
    W = pw.World(ls, P); S = W.simulate(ev.NOBS, 'r', np.random.default_rng(1000 + ls))
    f = pw.run_filters(W, S, ev.lams)
    L = run_A2b(W, S, N, ev.lams, 7000 + ls)
    return dict(ls=ls, N=N, **ev.dg(L, f))


if __name__ == '__main__':
    with Pool(4) as pool:
        dev = pool.map(one, [(ls, N) for ls in range(7, 13) for N in NG], chunksize=1)
        lam_sel = {}
        for N in NG:
            med = {l: np.median([r[f'R1_{l}'] for r in dev if r['N'] == N]) for l in ev.lams}
            lam_sel[N] = min(med, key=med.get)
        evl = pool.map(one, [(ls, N) for ls in range(61, 85) for N in NG], chunksize=1)
    summ = {}
    for N in NG:
        v = np.array([r[f'R1_{lam_sel[N]}'] for r in evl if r['N'] == N])
        summ[N] = dict(lam=lam_sel[N], median=float(np.median(v)), frac_le_0p1=float(np.mean(v <= 0.1)))
    qual = [N for N in NG if summ[N]['median'] <= 0.095]
    out = dict(lam_sel=lam_sel, summary=summ, smallest_qualifying_N=(qual[0] if qual else None), dev=dev, eval=evl)
    json.dump(out, open('results/phys/p4a_a2.json', 'w'), indent=0)
    for N in NG: print(N, summ[N])
    print('smallest qualifying N:', out['smallest_qualifying_N'])
