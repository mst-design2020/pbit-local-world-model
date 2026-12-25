"""c3 v2: learn link cost parameters from daily link counts (PLAN_C3.md v2).
Model: log P(state) = logmult - beta * sum_e (a_e L_e + b_e S4(L_e)),  a=t0, b=0.15 t0 c^-4.
mode 'c' : a known, b unknown (capacities).  mode 'tc': a and b unknown (free-flow time and capacity).
Methods: A1 mean-only with mean-field SUE, A2 mean-only with the Gibbs model, B maximum likelihood.
Expectations: exact enumeration (Small) or persistent PC chain (PCModel)."""
import os
import sys, json, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1, c1b
from c3 import Small, S4tab, mf_means

def stats_of(L, S4, free):
    return np.concatenate([L, S4], 1)[:, free]

class Exact:
    def __init__(self, sm): self.sm = sm; self.ex = True
    def moments(self, beta, a, b, free):
        sm = self.sm
        lw = sm.lm - beta * ((sm.L * a).sum(1) + (b * sm.S4).sum(1))
        m = lw.max(); p = np.exp(lw - m); Z = p.sum(); p /= Z
        T = stats_of(sm.L, sm.S4, free)
        ET = p @ T; dT = T - ET; EL = p @ sm.L; dL = sm.L - EL
        return dict(ET=ET, CT=(dT * p[:, None]).T @ dT, EL=EL, CLT=(dL * p[:, None]).T @ dT,
                    CL=(dL * p[:, None]).T @ dL, logZ=m + math.log(Z), ess=np.inf)

class PCModel:
    def __init__(self, w, beta, rs, target):
        self.w = w; self.beta = beta; self.rs = rs; self.target = target; self.ex = False
        self.od = np.repeat(np.arange(w['M']), w['n_m']); N = len(self.od)
        self.route = rs.integers(w['K'], size=N)
        self.loads = w['A'][self.od, self.route].sum(0).astype(np.int64)
        self.U = (w['A'].sum(1) > 0).astype(np.int64)
        self.xmax = N * w['K'] + 2; self.S4t = S4tab(self.xmax + 1); self.rounds = 0
    def moments(self, beta, a, b, free):
        w = self.w; x = np.arange(self.xmax + 1)
        T = a[:, None] + b[:, None] * x[None, :] ** 4; T[:, 0] = 0     # per-traveler marginal cost t_e(x)
        P = np.cumsum(T, 1); recs = []; n = 0; chunk = 1000
        while True:
            rec = np.zeros((chunk, w['E']), np.int64); par = np.zeros(chunk, np.int64)
            c1b.run_pc(self.od, self.route, self.loads, w['A'], self.U, T, beta, chunk,
                       int(self.rs.integers(1 << 30)), rec, par)
            recs.append(rec); n += chunk; self.rounds += chunk
            R = np.concatenate(recs); ess, _ = c1.ess_min(R, P)
            if (np.isfinite(ess) and ess >= self.target) or n >= 400_000: break
            chunk = n
        L = R.astype(float); S = self.S4t[R]; Tm = stats_of(L, S, free)
        ET = Tm.mean(0); dT = Tm - ET; EL = L.mean(0); dL = L - EL; k = len(R)
        return dict(ET=ET, CT=dT.T @ dT / k, EL=EL, CLT=dL.T @ dT / k, CL=dL.T @ dL / k,
                    ess=max(ess if np.isfinite(ess) else 1.0, 1.0))

def unpack(u, base_a, base_b, free, E):
    phi = np.concatenate([base_a, base_b]); phi[free] = np.exp(u)
    return phi[:E], phi[E:]

def pinv_tol(M):
    return np.linalg.pinv(M, rcond=1e-9, hermitian=True)

def loglik(model, beta, a, b, free, Tbar, D):
    mo = model.moments(beta, a, b, free)
    th = np.concatenate([a, b])[free]
    return -beta * D * (Tbar @ th) - D * mo['logZ']

def learn(kind, w, beta, data, free, base_a, base_b, model=None, maxit=200):
    """Newton (B) / Gauss-Newton (A1, A2) in log parameters with a pseudo-inverse.
    v2 (after run 1): Jacobi / column scaling before the pseudo-inverse, so a parameter whose value became
    small is not dropped as a null direction (run 1 stalled that way, log-likelihood below the truth's).
    Steps capped at max|du|<=1. Exact models and A1: backtracking line search; PC models: capped unit steps.
    Stop (discrepancy principle) when the Newton / Gauss-Newton decrement is at most its expectation at the
    true parameters, rank*(1+D/ESS): the remaining gain cannot be told from data and Monte Carlo noise."""
    E = w['E']; D = len(data); S4t = S4tab(w['N'] * w['K'] + 3)
    Tbar = stats_of(data.astype(float), S4t[data], free).mean(0)
    Lbar = data.mean(0); sdL = data.std(0)
    obs = sdL > 0
    seL = np.where(obs, sdL / math.sqrt(D), 1.0)
    u = np.log(np.concatenate([base_a, base_b])[free])
    exact = model is not None and model.ex
    hist = []
    def evalA(u_):
        a, b = unpack(u_, base_a, base_b, free, E)
        if kind == 'A1':
            L, _, _ = mf_means(w, beta, b / (0.15 * a), iters=400) if False else mf_ab(w, beta, a, b)
            return L, None
        mo = model.moments(beta, a, b, free); return mo['EL'], mo
    for it in range(maxit):
        a, b = unpack(u, base_a, base_b, free, E); phi = np.concatenate([a, b])[free]
        if kind == 'B':
            mo = model.moments(beta, a, b, free)
            g = -beta * D * (Tbar - mo['ET']) * phi                       # score in log params
            F = beta ** 2 * D * mo['CT'] * np.outer(phi, phi)             # Fisher in log params
            rc = 1e-9 if exact else 1e-6   # sampled covariance: looser numerical cutoff
            dsc = 1.0 / np.sqrt(np.maximum(np.diag(F), 1e-300)); Fs = F * np.outer(dsc, dsc)   # Jacobi scaling (v2)
            step = dsc * (np.linalg.pinv(Fs, rcond=rc, hermitian=True) @ (dsc * g)); dec = float(g @ step)
            sv = np.linalg.eigvalsh(Fs); rk = int((sv > rc * sv.max()).sum())
            hist.append(dec)
            if dec <= rk * (1 + D / mo['ess']): break      # remaining gain within data (+MC) noise: chi2(rank) at the truth
            step = np.clip(step, -1.0, 1.0); lin = float(g @ step)   # per-coordinate cap (v2): one runaway coordinate must not freeze the rest
            if exact:
                f0 = loglik(model, beta, a, b, free, Tbar, D); ok = False
                # Newton direction first; if the line search fails, the Jacobi-scaled gradient (always ascent)
                for cand in (step, np.clip(dsc ** 2 * g, -1.0, 1.0)):
                    lin = float(g @ cand); s = 1.0
                    if lin <= 0: continue
                    while s > 1e-4:
                        a2, b2 = unpack(u + s * cand, base_a, base_b, free, E)
                        if loglik(model, beta, a2, b2, free, Tbar, D) >= f0 + 0.25 * s * lin: ok = True; break
                        s *= 0.5
                    if ok: break
                if not ok: break
                u = u + s * cand
            else:
                u = u + step
        else:
            L, mo = evalA(u); r = (L - Lbar) / seL * obs
            if kind == 'A1':
                J = np.zeros((E, len(u)))
                for j in range(len(u)):
                    u2 = u.copy(); u2[j] += 0.02; J[:, j] = (evalA(u2)[0] - L) / 0.02
            else:
                J = -beta * mo['CLT'] * phi[None, :]
            J = J / seL[:, None] * obs[:, None]
            rc = 1e-9 if (exact or kind == 'A1') else 1e-6
            csc = 1.0 / np.maximum(np.linalg.norm(J, axis=0), 1e-300); Js = J * csc[None, :]      # column scaling (v2)
            step = -csc * (np.linalg.pinv(Js, rcond=rc) @ r)
            dec = float(r @ r - np.sum((r + J @ step) ** 2))
            sv = np.linalg.svd(Js, compute_uv=False); rk = int((sv > rc * sv.max()).sum())
            ess = mo['ess'] if (mo is not None and 'ess' in mo) else np.inf
            hist.append(dec)
            if dec <= rk * (1 + D / ess): break
            step = np.clip(step, -1.0, 1.0); lin = float(-2 * r @ (J @ step))
            if exact or kind == 'A1':
                f0 = r @ r; ok = False
                gr = -2 * J.T @ r                                     # descent direction of |r|^2
                for cand in (step, np.clip(csc ** 2 * gr, -1.0, 1.0)):
                    lin = float(gr @ cand); s = 1.0
                    if lin <= 0: continue
                    while s > 1e-4:
                        L2, _ = evalA(u + s * cand); r2 = (L2 - Lbar) / seL * obs
                        if r2 @ r2 <= f0 - 0.25 * s * lin: ok = True; break
                        s *= 0.5
                    if ok: break
                if not ok: break
                u = u + s * cand
            else:
                u = u + step
    return u, it + 1, hist[-1] if hist else None

def mf_ab(w, beta, a, b, keep=None, iters=600):
    """mean-field SUE with link cost a_e + b_e (x+1)^4 seen by a traveler (as in c3.mf_means)."""
    M, K, A = w['M'], w['K'], w['A']; n = w['n_m'].astype(float); E = w['E']
    mask = np.ones((M, K))
    if keep is not None:
        mask = np.zeros((M, K))
        for m, ks in enumerate(keep): mask[m, ks] = 1
    p = mask / mask.sum(1, keepdims=True)
    for it in range(1, iters + 1):
        L = (n[:, None, None] * p[:, :, None] * A).sum((0, 1))
        te = a + b * (L + 1) ** 4; c = (A * te).sum(-1)
        lg = np.where(mask > 0, -beta * c, -np.inf)
        q = np.exp(lg - lg.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
        p = p + (q - p) / min(it, 50)
    L = (n[:, None, None] * p[:, :, None] * A).sum((0, 1))
    cov = np.zeros((E, E))
    for m in range(M):
        Am = A[m].astype(float); mu = p[m] @ Am
        S = (p[m][:, None, None] * Am[:, :, None] * Am[:, None, :]).sum(0)
        cov += n[m] * (S - np.outer(mu, mu))
    return L, cov, p

def identifiable(F):
    """indices whose unit vector lies in the row space of F (individually identifiable)."""
    P = pinv_tol(F) @ F
    return np.abs(np.diag(P) - 1) < 1e-6

REG = {'R1': (4, 3, 24), 'R2': (3, 8, 16)}   # (grid, OD pairs, travelers): few vs many route-choice dof per link

def marg(sm, beta, a, b, inv, ng):
    lw = sm.lm - beta * ((sm.L * a).sum(1) + (b * sm.S4).sum(1)); p = np.exp(lw - lw.max()); p /= p.sum()
    return np.bincount(inv, weights=p, minlength=ng)

def kl(p, q):
    m = p > 0; return float(np.sum(p[m] * (np.log(p[m]) - np.log(np.maximum(q[m], 1e-300)))))

def run(seed, bt, D, dseed, mode, out, reg='R1'):
    G, M, N = REG[reg]
    w = c1.make_world(seed, N, G=G, M=M); beta = bt / w['tbar']; E = w['E']
    a_t = w['t0'].astype(float); b_t = 0.15 * a_t * w['cap'] ** -4.0
    sm = Small(w); exm = Exact(sm)
    free = np.zeros(2 * E, bool); free[E:] = True
    if mode == 'tc': free[:E] = True
    var = sm.L.max(0) > sm.L.min(0); free &= np.concatenate([var, var])   # links whose count never varies carry no information
    mo_t = exm.moments(beta, a_t, b_t, free)
    phi_t = np.concatenate([a_t, b_t])[free]
    F_B = mo_t['CT'] * np.outer(phi_t, phi_t)
    J = mo_t['CLT'] * phi_t[None, :]
    F_A = J.T @ pinv_tol(mo_t['CL']) @ J            # best mean-only (GMM) information
    idB = identifiable(F_B); idA = identifiable(F_A)
    vB = np.diag(pinv_tol(F_B)); vA = np.diag(pinv_tol(F_A))
    both = idA & idB
    fisher = dict(rank_B=int(np.linalg.matrix_rank(F_B, tol=1e-9 * np.abs(F_B).max())),
                  rank_A=int(np.linalg.matrix_rank(F_A, tol=1e-9 * np.abs(F_A).max())),
                  n_free=int(free.sum()), n_idB=int(idB.sum()), n_idA=int(idA.sum()),
                  var_ratio_med=float(np.median(vA[both] / vB[both])) if both.any() else None)
    rs = np.random.default_rng(dseed)
    ptrue = exm_probs = None
    lw = sm.lm - beta * ((sm.L * a_t).sum(1) + (b_t * sm.S4).sum(1)); p = np.exp(lw - lw.max()); p /= p.sum()
    data = sm.L[rs.choice(len(p), size=D, p=p)]
    # counterfactual: close the most used varying link whose removal leaves every OD a route
    A = w['A']; estar = keep = None
    for e in np.argsort(-mo_t['EL']):
        if not var[e]: continue
        kp = [[r for r in range(w['K']) if A[m, r, e] == 0] for m in range(w['M'])]
        if all(len(k) > 0 for k in kp): estar, keep = int(e), kp; break
    smc = Small(w, keep); exc = Exact(smc); allf = np.ones(2 * E, bool)
    _, inv0 = np.unique(sm.L, axis=0, return_inverse=True); inv0 = inv0.ravel(); ng0 = inv0.max() + 1
    _, invc = np.unique(smc.L, axis=0, return_inverse=True); invc = invc.ravel(); ngc = invc.max() + 1
    p0t = marg(sm, beta, a_t, b_t, inv0, ng0); pct = marg(smc, beta, a_t, b_t, invc, ngc)
    tc = exc.moments(beta, a_t, b_t, allf)
    # starting point: middle of the capacity range of the world family; free-flow time = network mean
    c0 = w['N'] / w['M'] * 0.45   # make_world draws cap from (N/M)*U(0.3,0.6): start at its centre
    base_a = a_t.copy(); base_b = 0.15 * a_t * c0 ** -4.0
    if mode == 'tc':
        base_a = np.full(E, a_t.mean()); base_b = 0.15 * base_a * c0 ** -4.0
    fi = np.where(free)[0]
    def evalu(u, mf=False):
        a, b = unpack(u, base_a, base_b, free, E)
        th = np.log(np.concatenate([a, b])[free]); tht = np.log(phi_t)
        err = np.abs(th - tht)
        capi = fi >= E; t0i = fi < E
        r = dict(cap_err=float(np.median(err[idB & capi])) if (idB & capi).any() else None,
                 cap_err_all=float(np.median(err[capi])))
        if mode == 'tc':
            r['t0_err'] = float(np.median(err[idB & t0i])) if (idB & t0i).any() else None
        if not mf:
            r['kl_fit'] = kl(p0t, marg(sm, beta, a, b, inv0, ng0)); r['kl_cf'] = kl(pct, marg(smc, beta, a, b, invc, ngc))
        if mf:
            Lc, Cc, _ = mf_ab(w, beta, a, b, keep=keep, iters=2000)
        else:
            mc = exc.moments(beta, a, b, allf); Lc, Cc = mc['EL'], mc['CL']
        r['cf_mean_err'] = float(np.linalg.norm(Lc - tc['EL']) / np.linalg.norm(tc['EL']))
        r['cf_cov_err'] = float(np.linalg.norm(Cc - tc['CL']) / np.linalg.norm(tc['CL']))
        return r
    res = dict(seed=seed, bt=bt, D=D, dseed=dseed, mode=mode, reg=reg, M=M, N=N, E=E, closed=estar, fisher=fisher,
               noise_x=float(np.linalg.norm(data.mean(0) - mo_t['EL']) / np.linalg.norm(mo_t['EL'])))
    t = time.time()
    u, it, d = learn('A1', w, beta, data, free, base_a, base_b)
    res['A1'] = dict(**evalu(u, mf=True), iters=it, dec=d); res['A1_in_gibbs'] = evalu(u)
    for kind in ('A2', 'B'):
        u, it, d = learn(kind, w, beta, data, free, base_a, base_b, model=exm)
        res[kind + '_exact'] = dict(**evalu(u), iters=it, dec=d)
        pm = PCModel(w, beta, np.random.default_rng(dseed * 31 + 7), target=max(200, 4 * D))
        u, it, d = learn(kind, w, beta, data, free, base_a, base_b, model=pm)
        res[kind + '_pc'] = dict(**evalu(u), iters=it, dec=d, pc_rounds=pm.rounds)
    res['true'] = evalu(np.log(phi_t))
    res['time'] = time.time() - t
    json.dump(res, open(out, 'w'), indent=1, default=float)
    return res

if __name__ == '__main__':
    a = sys.argv
    r = run(int(a[1]), float(a[2]), int(a[3]), int(a[4]), a[5], a[6], a[7] if len(a) > 7 else 'R1')
    print(json.dumps(r, default=float))
