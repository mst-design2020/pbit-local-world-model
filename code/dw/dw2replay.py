"""DW1 stage 2: common-observation replay for PFX health and reference accuracy (plan v5).

usage: python dw2replay.py N J snr rho inst T out.json
One history: the true world of instance `inst`, routes chosen by WG16-TS, observations from that run.
The same (route, observation) sequence is fed to FF, FF-mf, WG16, WG1 and to independent PFX replicates
(R and 2R). Stores per-day predictive marginals (before the day's observation) for every belief.
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dw1core import make_grid, dijkstra_path, obs_field, SNR, make_world, predict_field_refresh, gibbs_k2, nb_seed
from pfx import PFX
from dw2run import adjacency, prior_marginals, FF2, H_PRIOR, LMULT

R_REP = int(os.environ.get('DW2_RREP', '512'))
N_REP = int(os.environ.get('DW2_NREP', '4'))


def main():
    n, J, snr, rho, inst, T = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    outp = sys.argv[7]
    g = make_grid(n); E, V = g['E'], n * n
    ptr, idx, order = g['ptr'], g['idx'], g['order']
    A = adjacency(g)
    h = float(H_PRIOR['%d_%g' % (n, J)])
    q = prior_marginals(n, J, h, g)
    t0 = np.random.RandomState(10_000 + inst).uniform(1.0, 2.0, E)
    a, s = SNR[snr]
    nb_seed(int(np.random.RandomState([5, inst]).randint(2 ** 31 - 1)))
    x0 = (np.random.RandomState([6, inst]).random_sample(E) < q).astype(np.int8)
    gibbs_k2(x0, np.full(E, h), J, ptr, idx, order, 1000, np.zeros(5, np.int64))
    xs, nflip = make_world(g, h, J, rho, T, x0, np.random.RandomState([1, inst]))
    noise = np.random.RandomState([2, inst]).normal(0, s, (T, E))
    mus = t0[None, :] * (1.0 + a * xs)
    gam = float(np.exp(-rho))

    def path(w):
        return dijkstra_path(w, g['aptr'], g['anode'], g['aedge'], g['src'], g['dst'], V)

    # 1) history from WG16-TS (same code as dw2run)
    ons, dHs = [], []
    D = np.zeros(E); x = None
    for t in range(T):
        rng = np.random.RandomState([3, inst, t])
        nb_seed(int(np.random.RandomState([4, inst, t]).randint(2 ** 31 - 1)))
        if t == 0:
            x = (rng.random_sample(E) < q).astype(np.int8)
        else:
            D = predict_field_refresh(D, q, gam)
        Hf = h + D
        ops = np.zeros(5, np.int64)
        for _ in range(16):
            gibbs_k2(x, Hf, J, ptr, idx, order, 1, ops)
        mask = path(t0 * (1.0 + a * x))
        on = np.nonzero(mask)[0]
        dH = obs_field(mus[t, on] + noise[t, on], t0[on], a, s)
        D = D.copy(); D[on] += dH
        ons.append(on); dHs.append(dH)

    marg = {}
    # 2) analytic / chain beliefs on the fixed history
    for kind in ('FF', 'FFmf'):
        ff = FF2(g, h, J, q, meanfield=(kind == 'FFmf'))
        M = np.zeros((T, E))
        for t in range(T):
            if t > 0:
                ff.predict(rho)
            M[t] = ff.p
            ff.update(ons[t], dHs[t])
        marg[kind] = M
    for k in (1, 16, 64):
        rs = np.random.RandomState([7, inst, k])
        nb_seed(int(rs.randint(2 ** 31 - 1)))
        D = np.zeros(E); x = (rs.random_sample(E) < q).astype(np.int8)
        M = np.zeros((T, E))
        for t in range(T):
            if t > 0:
                D = predict_field_refresh(D, q, gam)
            Hf = h + D
            rb = np.zeros(E)
            ops = np.zeros(5, np.int64)
            for _ in range(k):
                gibbs_k2(x, Hf, J, ptr, idx, order, 1, ops)
                rb += 1.0 / (1.0 + np.exp(-np.clip(Hf + J * (A @ x), -500, 500)))
            M[t] = rb / k
            D = D.copy(); D[ons[t]] += dHs[t]
        marg['WG%d' % k] = M
    # 3) PFX replicates
    pf_info = {}
    L = int(np.ceil(LMULT / rho))
    for R, nrep in ((R_REP, N_REP), (2 * R_REP, 2)):
        for rep in range(nrep):
            rs = np.random.RandomState([8, inst, R, rep])
            nb_seed(int(rs.randint(2 ** 31 - 1)))
            X0 = np.empty((R, E), np.int8)
            for r in range(R):
                xr = (rs.random_sample(E) < q).astype(np.int8)
                gibbs_k2(xr, np.full(E, h), J, ptr, idx, order, 200, np.zeros(5, np.int64))
                X0[r] = xr
            pf = PFX(R, L, 1, rho, h, J, g, X0)
            M = np.zeros((T, E)); t1 = time.time()
            for t in range(T):
                if t > 0:
                    pf.predict()
                M[t] = pf.states().mean(0)
                pf.update(ons[t], dHs[t], rs)
            key = 'PFX%d_%d' % (R, rep)
            marg[key] = M
            pf_info[key] = dict(sec=time.time() - t1, ess=float(np.mean(pf.ess)), **pf.summary())
    np.savez_compressed(outp.replace('.json', '.npz'), xs=xs, **marg)
    json.dump(dict(n=n, J=J, snr=snr, rho=rho, inst=inst, T=T, nflip=int(nflip), L=L, R=R_REP, nrep=N_REP,
                   pf=pf_info), open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
