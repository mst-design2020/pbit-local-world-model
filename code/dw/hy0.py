"""HY1 step 0 (plan PLAN_HY1_v1.md): choose how to inject a prediction into a fixed-J Ising belief.
3x3, exact objects. Beliefs are held exactly (law of pi(h + D, J)), i.e. the many-sweep limit of WG,
so only the prediction mechanism differs. One common history: exact-filter TS routes and observations.

usage: python hy0.py J snr rho inst T out.json
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dw1core import (make_grid, dijkstra_path, obs_field, SNR, prior_h_exact, StateSpace, make_world,
                     FactoredFilter, predict_field_refresh)
from dw1brun import project_field, logit

N = 3


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


class FFvec(FactoredFilter):
    """Factored filter with a per-edge field vector (used for the calibrated FF)."""

    def __init__(self, g, hvec, J, q0, meanfield=False, nsteps=8):
        super().__init__(g, 0.0, J, q0, meanfield, nsteps)
        self.hv = np.asarray(hvec, float)
        for e in range(self.E):
            c, _ = self.cfg[e]
            self.cfg[e] = (c, sig(self.hv[e] + J * c.sum(1)))

    def phi(self, p):
        out = np.empty(self.E)
        for e in range(self.E):
            pn = p[self.nb[e]]
            if self.meanfield:
                out[e] = sig(self.hv[e] + self.J * pn.sum())
            else:
                c, s = self.cfg[e]
                out[e] = np.prod(np.where(c > 0, pn, 1 - pn), axis=1) @ s
        return out


def calibrated_h(g, J, q, meanfield=False):
    """Per-edge fields such that the factored closure is stationary at the true prior marginals:
    phi_e(q; h_e) = q_e (1-D bisection per edge; phi_e is increasing in h_e)."""
    ptr, idx = g['ptr'], g['idx']
    hv = np.zeros(g['E'])
    for e in range(g['E']):
        nb = idx[ptr[e]:ptr[e + 1]]; d = len(nb)
        c = ((np.arange(2 ** d)[:, None] >> np.arange(d)) & 1).astype(float)
        w = np.prod(np.where(c > 0, q[nb], 1 - q[nb]), axis=1)
        f = (lambda x: sig(x + J * q[nb].sum()) - q[e]) if meanfield else (lambda x: w @ sig(x + J * c.sum(1)) - q[e])
        lo, hi = -30.0, 30.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0:
                hi = mid
            else:
                lo = mid
        hv[e] = 0.5 * (lo + hi)
    return hv


def ff_step(g, h, J, m, rho, meanfield):
    ff = FactoredFilter(g, h, J, np.clip(m, 1e-12, 1 - 1e-12), meanfield=meanfield)
    ff.predict(rho)
    return ff.p


def main():
    J, snr, rho, inst, T, outp = float(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    g = make_grid(N); E, V = g['E'], N * N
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

    # history: exact-filter TS
    post = SS.prior.copy(); hist = []; exact_pred = []
    rng = np.random.RandomState([3, inst])
    for t in range(T):
        pred = SS.predict(post, rho) if t > 0 else post
        exact_pred.append(pred)
        x = SS.X[rng.choice(SS.S, p=pred)]
        on = np.nonzero(path(t0 * (1.0 + a * x)))[0]
        dH = obs_field(mus[t, on] + noise[t, on], t0[on], a, s)
        hist.append((on, dH))
        lp = np.log(np.clip(pred, 1e-300, 1)) + SS.loglik(on, dH)
        post = np.exp(lp - lp.max()); post /= post.sum()

    lq = logit(q)
    A = np.zeros((E, E))
    for e in range(E):
        A[e, g['idx'][g['ptr'][e]:g['ptr'][e + 1]]] = 1.0
    fq = {mf: ff_step(g, h, J, q, rho, mf) for mf in (False, True)}
    hcal = {mf: calibrated_h(g, J, q, mf) for mf in (False, True)}

    def predict_D(kind, D):
        if rho == 0:
            return D
        m = SS.marg(SS.ising(h + D))
        if kind == 'REF':
            return predict_field_refresh(D, q, gam)
        if kind == 'GAM':
            return gam * D
        if kind in ('SA', 'SAmf'):
            p = ff_step(g, h, J, m, rho, kind == 'SAmf')
            return D + logit(np.clip(p, 1e-12, 1 - 1e-12)) - logit(np.clip(m, 1e-12, 1 - 1e-12))
        if kind in ('SAa', 'SAmfa'):
            mf = kind == 'SAmfa'
            p = ff_step(g, h, J, m, rho, mf)
            return D + (logit(np.clip(p, 1e-12, 1 - 1e-12)) - logit(np.clip(m, 1e-12, 1 - 1e-12))) - (logit(fq[mf]) - lq)
        if kind == 'PROJa':
            p = ff_step(g, h, J, m, rho, False)
            tgt = sig(logit(np.clip(p, 1e-12, 1 - 1e-12)) - (logit(fq[False]) - lq))
            return project_field(SS, h, D, tgt)
        if kind in ('PROJlr', 'PROJlrmf'):
            # anchored factored target, field step by the mean-field linear-response inverse of the
            # covariance (Kappen and Rodriguez 1998): dD = (logit t - logit m) - J A (t - m)
            mf = kind == 'PROJlrmf'
            p = ff_step(g, h, J, m, rho, mf)
            tgt = sig(logit(np.clip(p, 1e-12, 1 - 1e-12)) - (logit(fq[mf]) - lq))
            return D + (logit(tgt) - logit(np.clip(m, 1e-12, 1 - 1e-12))) - J * (A @ (tgt - m))
        if kind == 'SIM':                      # true dynamics applied to the belief, then re-projected
            return project_field(SS, h, D, SS.marg(SS.predict(SS.ising(h + D), rho)))
        raise ValueError(kind)

    kinds = ['REF', 'GAM', 'SA', 'SAa', 'SAmf', 'SAmfa', 'PROJa', 'PROJlr', 'PROJlrmf', 'SIM']
    out = dict(J=J, snr=snr, rho=rho, inst=inst, T=T, nflip=int(nflip), res={}, drift={})
    for kind in kinds:
        D = np.zeros(E); tv = []; me = []; pc = []; br = []
        for t in range(T):
            if t > 0:
                D = predict_D(kind, D)
            law = SS.ising(h + D); ex = exact_pred[t]
            tv.append(0.5 * np.abs(law - ex).sum()); m = SS.marg(law)
            me.append(np.abs(m - SS.marg(ex)).mean()); pc.append(np.abs(SS.paircov(law) - SS.paircov(ex)).mean())
            br.append(((m - xs[t]) ** 2).mean())
            on, dH = hist[t]; D = D.copy(); D[on] += dH
        out['res'][kind] = dict(tv=float(np.mean(tv)), me=float(np.mean(me)), pc=float(np.mean(pc)), brier=float(np.mean(br)))
    for kind, (hh, mf) in {'FF': (None, False), 'FFmf': (None, True), 'FFcal': (hcal[False], False), 'FFmfcal': (hcal[True], True)}.items():
        ff = FactoredFilter(g, h, J, q, meanfield=mf) if hh is None else FFvec(g, hh, J, q, meanfield=mf)
        tv = []; me = []; br = []
        for t in range(T):
            if t > 0:
                ff.predict(rho)
            law = SS.law_of_product(ff.p); ex = exact_pred[t]
            tv.append(0.5 * np.abs(law - ex).sum()); me.append(np.abs(ff.p - SS.marg(ex)).mean()); br.append(((ff.p - xs[t]) ** 2).mean())
            ff.update(*hist[t])
        out['res'][kind] = dict(tv=float(np.mean(tv)), me=float(np.mean(me)), brier=float(np.mean(br)))
    # drift test: no observations, 300 days from the prior
    if rho > 0:
        for kind in kinds:
            D = np.zeros(E)
            for _ in range(300):
                D = predict_D(kind, D)
            law = SS.ising(h + D)
            out['drift'][kind] = dict(mean=float(SS.marg(law).mean()), tv_prior=float(0.5 * np.abs(law - SS.prior).sum()))
        for kind, (hh, mf) in {'FF': (None, False), 'FFcal': (hcal[False], False)}.items():
            ff = FactoredFilter(g, h, J, q, meanfield=mf) if hh is None else FFvec(g, hh, J, q, meanfield=mf)
            for _ in range(300):
                ff.predict(rho)
            out['drift'][kind] = dict(mean=float(ff.p.mean()), tv_prior=float(0.5 * np.abs(SS.law_of_product(ff.p) - SS.prior).sum()))
    out['q_mean'] = float(q.mean())
    json.dump(out, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
