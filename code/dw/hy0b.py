"""HY1 step 0b: the chosen field predictions with a real 16-sweep chain on 3x3, against the exact filter.
Same history as hy0.py (exact-filter TS). Posterior marginals for the prediction come either from
POST extra sweeps after the day's evidence ('p' suffix) or from the pre-evidence Rao-Blackwellised
marginals updated diagonally on the observed edges ('d' suffix, no extra sweeps).

usage: python hy0b.py J snr rho inst T out.json
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dw1core import (make_grid, dijkstra_path, obs_field, SNR, prior_h_exact, StateSpace, make_world,
                     FactoredFilter, predict_field_refresh, gibbs_k2, nb_seed)
from hyfield import HyPredictor, _logit, _sig

N = 3; K = 16; POST = 2


def main():
    J, snr, rho, inst, T, outp = float(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    g = make_grid(N); E, V = g['E'], N * N
    ptr, idx, order = g['ptr'], g['idx'], g['order']
    A = np.zeros((E, E))
    for e in range(E):
        A[e, idx[ptr[e]:ptr[e + 1]]] = 1.0
    h = prior_h_exact(g, J)
    SS = StateSpace(g, h, J); q = SS.q
    t0 = np.random.RandomState(10_000 + inst).uniform(1.0, 2.0, E)
    a, s = SNR[snr]
    rsw = np.random.RandomState([1, inst])
    x0 = SS.X[rsw.choice(SS.S, p=SS.prior)].copy()
    xs, nflip = make_world(g, h, J, rho, T, x0, rsw)
    noise = np.random.RandomState([2, inst]).normal(0, s, (T, E))
    mus = t0[None, :] * (1.0 + a * xs)
    gam = float(np.exp(-rho))

    def path(w):
        return dijkstra_path(w, g['aptr'], g['anode'], g['aedge'], g['src'], g['dst'], V)

    post = SS.prior.copy(); hist = []; exm = []
    rng = np.random.RandomState([3, inst])
    for t in range(T):
        pred = SS.predict(post, rho) if t > 0 else post
        exm.append(SS.marg(pred))
        x = SS.X[rng.choice(SS.S, p=pred)]
        on = np.nonzero(path(t0 * (1.0 + a * x)))[0]
        dH = obs_field(mus[t, on] + noise[t, on], t0[on], a, s)
        hist.append((on, dH))
        lp = np.log(np.clip(pred, 1e-300, 1)) + SS.loglik(on, dH)
        post = np.exp(lp - lp.max()); post /= post.sum()
    exm = np.array(exm)

    hp = HyPredictor(lambda m, mf: FactoredFilter(g, h, J, m, meanfield=mf), q, J, A, rho)
    out = dict(J=J, snr=snr, rho=rho, inst=inst, T=T, res={})
    for kind in ['REF', 'REF18', 'LRp', 'LRd', 'LRmfp', 'LRmfd', 'SAad']:
        base = 'REF' if kind.startswith('REF') else kind[:-1]
        kk = 18 if kind == 'REF18' else K
        nb_seed(int(np.random.RandomState([9, inst]).randint(2 ** 31 - 1)))
        rs = np.random.RandomState([7, inst])
        D = np.zeros(E); x = (rs.random_sample(E) < q).astype(np.int8)
        mpost = q.copy(); me = []; br = []
        ops = np.zeros(5, np.int64)
        for t in range(T):
            if t > 0:
                if base == 'REF':
                    D = predict_field_refresh(D, q, gam)
                else:
                    D = hp.predict(base, D, mpost)
            Hf = h + D
            rb = np.zeros(E)
            for _ in range(kk):
                gibbs_k2(x, Hf, J, ptr, idx, order, 1, ops)
                rb += _sig(Hf + J * (A @ x))
            rb /= kk
            me.append(np.abs(rb - exm[t]).mean()); br.append(((rb - xs[t]) ** 2).mean())
            on, dH = hist[t]
            D = D.copy(); D[on] += dH
            if kind.endswith('p'):
                Hf = h + D; rbp = np.zeros(E)
                for _ in range(POST):
                    gibbs_k2(x, Hf, J, ptr, idx, order, 1, ops)
                    rbp += _sig(Hf + J * (A @ x))
                mpost = rbp / POST
            else:
                mpost = rb.copy(); mpost[on] = _sig(_logit(rb[on]) + dH)
        out['res'][kind] = dict(me=float(np.mean(me)), brier=float(np.mean(br)), sweeps=kk + (POST if kind.endswith('p') else 0))
    json.dump(out, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
