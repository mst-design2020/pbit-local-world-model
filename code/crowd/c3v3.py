"""c3 v3 (PLAN_C3.md v3): MAP with one shared Gaussian prior on log parameters for A1, A2, B.
A1/A2: Gaussian likelihood of the observed mean link counts (covariance = sample covariance / D, pseudo-inverse);
A1 with mean-field SUE, A2 with the exact Gibbs model. B: full-data likelihood. Secondary: Laplace posterior predictive."""
import os
import sys, json, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1
from c3 import Small, S4tab
from c3v2 import Exact, PCModel, mf_ab, marg, kl, stats_of, unpack

TOL = 1e-3   # Newton decrement tolerance (nats); MAP is unique under the prior, so this is a numerical tolerance

def objective_parts(kind, model, w, beta, u, ctx):
    """returns (neg log posterior, gradient, Gauss-Newton/Fisher Hessian, ess) in log parameters u."""
    E = w['E']; free = ctx['free']; a, b = unpack(u, ctx['base_a'], ctx['base_b'], free, E)
    phi = np.concatenate([a, b])[free]; D = ctx['D']
    du = u - ctx['mu0']; P = ctx['prec']
    pri = 0.5 * du @ (P * du); gpri = P * du
    if kind == 'B':
        mo = model.moments(beta, a, b, free)
        nll = None
        if model.ex:
            th = phi; nll = beta * D * (ctx['Tbar'] @ th) + D * mo['logZ']
        g = beta * D * (ctx['Tbar'] - mo['ET']) * phi
        H = beta ** 2 * D * mo['CT'] * np.outer(phi, phi)
        ess = mo['ess']
    else:
        if kind == 'A1':
            L = mf_ab(w, beta, a, b)[0]
            J = np.zeros((E, len(u)))
            for j in range(len(u)):
                u2 = u.copy(); u2[j] += 0.02
                a2, b2 = unpack(u2, ctx['base_a'], ctx['base_b'], free, E)
                J[:, j] = (mf_ab(w, beta, a2, b2)[0] - L) / 0.02
            ess = np.inf
        else:
            mo = model.moments(beta, a, b, free); L = mo['EL']
            J = -beta * mo['CLT'] * phi[None, :]; ess = mo['ess']
        r = L - ctx['Lbar']; Wm = ctx['Wmean']
        nll = 0.5 * r @ Wm @ r
        g = J.T @ Wm @ r; H = J.T @ Wm @ J
    tot = None if nll is None else nll + pri
    return tot, g + gpri, H + np.diag(P), ess

def learn_map(kind, w, beta, ctx, model=None, maxit=200):
    u = ctx['mu0'].copy(); exact = (kind == 'A1') or (model is not None and model.ex)
    D = ctx['D']; n = len(u)
    for it in range(maxit):
        f0, g, H, ess = objective_parts(kind, model, w, beta, u, ctx)
        step = -np.linalg.solve(H, g); dec = float(-g @ step)
        if exact:
            if dec < TOL: break
        else:
            if dec <= n * D / ess: break
        step = np.clip(step, -1.0, 1.0)
        if exact:
            if kind == 'B': f0 = neglogpost_B(model, w, beta, u, ctx)
            ok = False
            # clipped Newton step first; if it fails, the diagonally scaled gradient (always a descent direction)
            for cand in (step, np.clip(-g / np.diag(H), -1.0, 1.0)):
                lin = float(g @ cand); s = 1.0
                if lin >= 0: continue
                while s > 1e-6:
                    f1 = objective_parts(kind, model, w, beta, u + s * cand, ctx)[0] if kind != 'B' else \
                        neglogpost_B(model, w, beta, u + s * cand, ctx)
                    if f1 <= f0 + 0.25 * s * lin: ok = True; break
                    s *= 0.5
                if ok: break
            if not ok: break
            u = u + s * cand
        else:
            u = u + step
    return u, it + 1, dec, H

def neglogpost_B(model, w, beta, u, ctx):
    E = w['E']; free = ctx['free']; a, b = unpack(u, ctx['base_a'], ctx['base_b'], free, E)
    sm = model.sm
    lw = sm.lm - beta * ((sm.L * a).sum(1) + (b * sm.S4).sum(1)); m = lw.max(); logZ = m + math.log(np.exp(lw - m).sum())
    th = np.concatenate([a, b])[free]; du = u - ctx['mu0']
    return beta * ctx['D'] * (ctx['Tbar'] @ th) + ctx['D'] * logZ + 0.5 * du @ (ctx['prec'] * du)

def run(seed, bt, D, dseed, mode, s_prior, out, with_pc=True):
    w = c1.make_world(seed, 24); beta = bt / w['tbar']; E = w['E']
    a_t = w['t0'].astype(float); b_t = 0.15 * a_t * w['cap'] ** -4.0
    sm = Small(w); exm = Exact(sm)
    var = sm.L.max(0) > sm.L.min(0)
    free = np.zeros(2 * E, bool); free[E:] = True
    if mode == 'tc': free[:E] = True
    free &= np.concatenate([var, var])
    lw = sm.lm - beta * ((sm.L * a_t).sum(1) + (b_t * sm.S4).sum(1)); p = np.exp(lw - lw.max()); p /= p.sum()
    rs = np.random.default_rng(dseed * 1000 + seed)
    data = sm.L[rs.choice(len(p), size=D, p=p)]
    # counterfactual: close the most used varying link that leaves every OD a route
    EL_t = p @ sm.L; A = w['A']; estar = keep = None
    for e in np.argsort(-EL_t):
        if not var[e]: continue
        kp = [[r for r in range(w['K']) if A[m, r, e] == 0] for m in range(w['M'])]
        if all(len(k) > 0 for k in kp): estar, keep = int(e), kp; break
    smc = Small(w, keep); exc = Exact(smc); allf = np.ones(2 * E, bool)
    _, inv0 = np.unique(sm.L, axis=0, return_inverse=True); inv0 = inv0.ravel(); ng0 = inv0.max() + 1
    _, invc = np.unique(smc.L, axis=0, return_inverse=True); invc = invc.ravel(); ngc = invc.max() + 1
    p0t = marg(sm, beta, a_t, b_t, inv0, ng0); pct = marg(smc, beta, a_t, b_t, invc, ngc)
    tc = exc.moments(beta, a_t, b_t, allf)
    # prior: log c ~ N(log c0, s^2) -> log b ~ N(log(0.15 a) - 4 log c0, (4s)^2); log t0 ~ N(log mean t0, s^2) in tc
    c0 = w['N'] / w['M'] * 0.45
    base_a = a_t.copy()
    if mode == 'tc': base_a = np.full(E, a_t.mean())
    base_b = 0.15 * base_a * c0 ** -4.0
    fi = np.where(free)[0]
    mu0 = np.log(np.concatenate([base_a, base_b])[free])
    sd = np.where(fi >= E, 4 * s_prior, s_prior)
    S4t = S4tab(w['N'] * w['K'] + 3)
    Sig = np.cov(data.T.astype(float), bias=False) / D
    ctx = dict(free=free, base_a=base_a, base_b=base_b, D=D, mu0=mu0, prec=1.0 / sd ** 2,
               Tbar=stats_of(data.astype(float), S4t[data], free).mean(0), Lbar=data.mean(0),
               Wmean=np.linalg.pinv(Sig, rcond=1e-9, hermitian=True))
    phi_t = np.concatenate([a_t, b_t])[free]
    def predict(u):
        a, b = unpack(u, base_a, base_b, free, E)
        mc = exc.moments(beta, a, b, allf)
        return a, b, mc
    def evalu(u, mf=False):
        a, b, mc = predict(u)
        err = np.abs(u - np.log(phi_t)) / np.where(fi >= E, 4.0, 1.0)     # error in log c (and log t0)
        r = dict(cap_err=float(np.median(err[fi >= E])),
                 kl_fit=kl(p0t, marg(sm, beta, a, b, inv0, ng0)), kl_cf=kl(pct, marg(smc, beta, a, b, invc, ngc)))
        if mode == 'tc': r['t0_err'] = float(np.median(err[fi < E]))
        if mf:
            Lc, Cc, _ = mf_ab(w, beta, a, b, keep=keep, iters=2000)
        else:
            Lc, Cc = mc['EL'], mc['CL']
        r['cf_mean_err'] = float(np.linalg.norm(Lc - tc['EL']) / np.linalg.norm(tc['EL']))
        r['cf_cov_err'] = float(np.linalg.norm(Cc - tc['CL']) / np.linalg.norm(tc['CL']))
        return r
    def laplace(u, H, k=20):
        rr = np.random.default_rng(dseed * 7 + seed); Cv = np.linalg.inv(H); Cv = (Cv + Cv.T) / 2
        Lc = np.linalg.cholesky(Cv + 1e-12 * np.eye(len(u)))
        q = np.zeros(ngc); Ls = []
        for _ in range(k):
            uu = u + Lc @ rr.standard_normal(len(u)); a, b = unpack(uu, base_a, base_b, free, E)
            q += marg(smc, beta, a, b, invc, ngc) / k
            Ls.append(exc.moments(beta, a, b, allf)['EL'])
        Lm = np.mean(Ls, 0)
        return dict(kl_cf=kl(pct, q), cf_mean_err=float(np.linalg.norm(Lm - tc['EL']) / np.linalg.norm(tc['EL'])))
    res = dict(seed=seed, bt=bt, D=D, dseed=dseed, mode=mode, s_prior=s_prior, E=E, closed=estar,
               n_free=int(free.sum()))
    t = time.time()
    res['prior_only'] = evalu(mu0)
    u, it, d, H = learn_map('A1', w, beta, ctx)
    res['A1'] = dict(**evalu(u, mf=True), iters=it, dec=d); res['A1_in_gibbs'] = evalu(u)
    for kind in ('A2', 'B'):
        u, it, d, H = learn_map(kind, w, beta, ctx, model=exm)
        res[kind + '_exact'] = dict(**evalu(u), iters=it, dec=d)
        res[kind + '_laplace'] = laplace(u, H)
        if with_pc:
            pm = PCModel(w, beta, np.random.default_rng(dseed * 31 + seed), target=max(200, 4 * D))
            u, it, d, H = learn_map(kind, w, beta, ctx, model=pm)
            res[kind + '_pc'] = dict(**evalu(u), iters=it, dec=d, pc_rounds=pm.rounds)
    res['true'] = evalu(np.log(phi_t))
    res['time'] = time.time() - t
    json.dump(res, open(out, 'w'), indent=1, default=float)
    return res

if __name__ == '__main__':
    a = sys.argv
    run(int(a[1]), float(a[2]), int(a[3]), int(a[4]), a[5], float(a[6]), a[7], with_pc=(len(a) <= 8 or a[8] != 'nopc'))
