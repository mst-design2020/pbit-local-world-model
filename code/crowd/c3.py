"""c3: learn per-link capacities from daily link counts. See PLAN_C3.md.
A1 mean-only with mean-field SUE, A2 mean-only with Gibbs model, B maximum likelihood (match E[S4]).
Model expectations: exact enumeration (i) or PC samples (ii)."""
import os
import sys, json, itertools, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1, c1b

def S4tab(xmax):
    k = np.arange(xmax + 1, dtype=float)
    return np.cumsum(k ** 4)

class Small:
    """exact enumeration over count vectors for a c1 world (optionally with routes removed)"""
    def __init__(self, w, keep=None):
        self.w = w; M, K = w['M'], w['K']
        keep = keep if keep is not None else [list(range(K)) for _ in range(M)]
        self.keep = keep
        Cs = []; Ls = []; lms = []
        for m in range(M):
            ks = keep[m]
            C = c1.comps(int(w['n_m'][m]), len(ks))
            Ls.append(C @ w['A'][m][ks]); lms.append(c1.logmultinom(C)); Cs.append(C)
        grids = itertools.product(*[range(len(C)) for C in Cs])
        L = []; lm = []
        for g in grids:
            L.append(sum(Ls[m][g[m]] for m in range(M))); lm.append(sum(lms[m][g[m]] for m in range(M)))
        self.L = np.array(L, np.int64); self.lm = np.array(lm)
        self.S4 = S4tab(int(self.L.max()) + 1)[self.L]
    def logw(self, beta, wv):
        t0 = self.w['t0']
        phi = (self.L * t0).sum(1) + (0.15 * t0 * wv * self.S4).sum(1)
        return self.lm - beta * phi
    def probs(self, beta, wv):
        lw = self.logw(beta, wv); lw -= lw.max(); p = np.exp(lw); return p / p.sum()
    def moments(self, beta, wv):
        p = self.probs(beta, wv)
        Ex = p @ self.L; ES = p @ self.S4
        dx = self.L - Ex; dS = self.S4 - ES
        return dict(Ex=Ex, ES=ES, VS=p @ (dS ** 2), CxS=p @ (dx * dS), Vx=p @ (dx ** 2),
                    cov=(dx * p[:, None]).T @ dx)

def make_T(w, wv, xmax):
    x = np.arange(xmax + 1)
    T = w['t0'][:, None] * (1 + 0.15 * wv[:, None] * x[None, :] ** 4); T[:, 0] = 0
    return T

class PCModel:
    """persistent PC chain; moments from samples until ESS >= target"""
    def __init__(self, w, beta, rs, target=200):
        self.w = w; self.beta = beta; self.rs = rs; self.target = target
        self.od = np.repeat(np.arange(w['M']), w['n_m']); N = len(self.od)
        self.route = rs.integers(w['K'], size=N)
        self.loads = w['A'][self.od, self.route].sum(0).astype(np.int64)
        self.U = (w['A'].sum(1) > 0).astype(np.int64)
        self.xmax = N * w['K'] + 2; self.S4t = S4tab(self.xmax + 1)
        self.rounds = 0
    def moments(self, wv):
        w = self.w; T = make_T(w, wv, self.xmax); P = np.cumsum(T, 1)
        recs = []; n = 0; chunk = 1000
        while True:
            rec = np.zeros((chunk, w['E']), np.int64); par = np.zeros(chunk, np.int64)
            c1b.run_pc(self.od, self.route, self.loads, w['A'], self.U, T, self.beta, chunk,
                       int(self.rs.integers(1 << 30)), rec, par)
            recs.append(rec); n += chunk; self.rounds += chunk
            R = np.concatenate(recs)
            ess, tau = c1.ess_min(R, P)
            if (np.isfinite(ess) and ess >= self.target) or n >= 200_000:
                break
            chunk = n
        S = self.S4t[R].astype(float); X = R.astype(float)
        Ex = X.mean(0); ES = S.mean(0); dx = X - Ex; dS = S - ES
        essf = max(ess if np.isfinite(ess) else 1.0, 1.0)
        return dict(Ex=Ex, ES=ES, VS=(dS ** 2).mean(0), CxS=(dx * dS).mean(0), Vx=(dx ** 2).mean(0),
                    cov=np.cov(X.T, bias=True), ess=essf)

def mf_means(w, beta, wv, keep=None, iters=600, p0=None):
    M, K, A = w['M'], w['K'], w['A']
    n = w['n_m'].astype(float); E = w['E']; t0 = w['t0']
    mask = np.zeros((M, K)) if keep is not None else np.ones((M, K))
    if keep is not None:
        for m, ks in enumerate(keep): mask[m, ks] = 1
    p = p0.copy() if p0 is not None else mask / mask.sum(1, keepdims=True)
    for it in range(1, iters + 1):
        L = (n[:, None, None] * p[:, :, None] * A).sum((0, 1))
        te = t0 * (1 + 0.15 * wv * (L + 1) ** 4)
        c = (A * te).sum(-1)
        lg = -beta * c; lg = np.where(mask > 0, lg, -np.inf)
        q = np.exp(lg - lg.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
        p = p + (q - p) / min(it, 50)
    L = (n[:, None, None] * p[:, :, None] * A).sum((0, 1))
    cov = np.zeros((E, E))
    for m in range(M):
        Am = A[m].astype(float); mu = p[m] @ Am
        S = (p[m][:, None, None] * Am[:, :, None] * Am[:, None, :]).sum(0)
        cov += n[m] * (S - np.outer(mu, mu))
    return L, cov, p

def learn(kind, w, beta, data, ident, model=None, maxit=200):
    """kind: A1, A2, B. model: Small (exact) or PCModel (samples) for A2/B."""
    E = w['E']; t0 = w['t0']; D = len(data)
    xmax = int(data.max()) + 2
    S4t = S4tab(max(xmax, w['N'] * w['K'] + 3))
    Sd = S4t[data]; xbar = data.mean(0); Sbar = Sd.mean(0)
    sd_x = data.std(0) + 1e-9; sd_S = Sd.std(0) + 1e-9
    u = np.full(E, math.log((w['N'] / w['M'] * 0.45) ** -4))   # start: middle of the capacity range
    p0 = None; hist = []
    for it in range(maxit):
        wv = np.exp(u)
        if kind == 'A1':
            L, _, p0 = mf_means(w, beta, wv, p0=p0)
            diff = L - xbar
            g = np.zeros(E)
            for e in np.where(ident)[0]:
                u2 = u.copy(); u2[e] += 0.05
                L2, _, _ = mf_means(w, beta, np.exp(u2), iters=150, p0=p0)
                g[e] = (L2[e] - L[e]) / 0.05
            se = sd_x / math.sqrt(D)
            step = np.where(np.abs(g) > 1e-9, -diff / np.where(np.abs(g) > 1e-9, g, 1), 0.0)
        else:
            mo = model.moments(beta, wv) if isinstance(model, Small) else model.moments(wv)
            sm = 1.0 / math.sqrt(mo['ess']) if 'ess' in mo else 0.0
            if kind == 'A2':
                diff = mo['Ex'] - xbar; deriv = -beta * 0.15 * t0 * wv * mo['CxS']
                se = np.sqrt(sd_x ** 2 / D + mo['Vx'] * sm ** 2)
            else:
                diff = mo['ES'] - Sbar; deriv = -beta * 0.15 * t0 * wv * mo['VS']
                se = np.sqrt(sd_S ** 2 / D + mo['VS'] * sm ** 2)
            step = np.where(np.abs(deriv) > 1e-12, -diff / np.where(np.abs(deriv) > 1e-12, deriv, 1), 0.0)
        step = np.clip(0.5 * step, -1, 1) * ident
        z = np.abs(diff[ident]) / (se[ident] + 1e-12)
        hist.append(float(z.max()))
        if z.max() < 2:
            break
        u = u + step
    return u, it + 1, hist[-1]

def run(seed, bt, D, dseed, out):
    w = c1.make_world(seed, 24); beta = bt / w['tbar']
    ctrue = w['cap']; wtrue = ctrue ** -4.0
    ex = Small(w)
    ptrue = ex.probs(beta, wtrue)
    ident = (ex.L.max(0) > ex.L.min(0))
    rs = np.random.default_rng(dseed)
    data = ex.L[rs.choice(len(ptrue), size=D, p=ptrue)]
    # data-only noise reference: model statistics at the true c vs data statistics
    mo_true = ex.moments(beta, wtrue)
    S4t = S4tab(w['N'] * w['K'] + 3)
    noise = dict(x=float(np.linalg.norm(data.mean(0) - mo_true['Ex']) / np.linalg.norm(mo_true['Ex'])))
    # counterfactual: close the most used identifiable link whose removal leaves every OD a route
    A = w['A']; order = np.argsort(-mo_true['Ex'])
    estar, keep = None, None
    for e in order:
        if not ident[e]: continue
        kp = [[r for r in range(w['K']) if A[m, r, e] == 0] for m in range(w['M'])]
        if all(len(k) > 0 for k in kp):
            estar, keep = int(e), kp; break
    exc = Small(w, keep)
    tc = exc.moments(beta, wtrue)
    res = dict(seed=seed, bt=bt, D=D, dseed=dseed, E=w['E'], n_ident=int(ident.sum()), closed=estar,
               noise=noise)
    def evalu(u, own_mf=False):
        wv = np.exp(u); ch = np.exp(-u / 4)
        cap_err = float(np.median(np.abs(np.log(ch[ident]) - np.log(ctrue[ident]))))
        if own_mf:
            Lc, Cc, _ = mf_means(w, beta, wv, keep=keep, iters=2000)
        else:
            mc = exc.moments(beta, wv); Lc, Cc = mc['Ex'], mc['cov']
        return dict(cap_err=cap_err,
                    cf_mean_err=float(np.linalg.norm(Lc - tc['Ex']) / np.linalg.norm(tc['Ex'])),
                    cf_cov_err=float(np.linalg.norm(Cc - tc['cov']) / np.linalg.norm(tc['cov'])))
    t = time.time()
    u, it, z = learn('A1', w, beta, data, ident)
    res['A1'] = dict(**evalu(u, own_mf=True), iters=it, zmax=z)
    res['A1_in_gibbs'] = evalu(u)
    for kind in ('A2', 'B'):
        u, it, z = learn(kind, w, beta, data, ident, model=ex)
        res[kind + '_exact'] = dict(**evalu(u), iters=it, zmax=z)
        pm = PCModel(w, beta, np.random.default_rng(dseed * 31 + 7))
        u, it, z = learn(kind, w, beta, data, ident, model=pm)
        res[kind + '_pc'] = dict(**evalu(u), iters=it, zmax=z, pc_rounds=pm.rounds)
    # reference: the true capacities
    res['true_c'] = evalu(np.log(wtrue))
    res['time'] = time.time() - t
    json.dump(res, open(out, 'w'), indent=1, default=float)
    return res

if __name__ == '__main__':
    seed, bt, D, dseed, out = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    r = run(seed, bt, D, dseed, out)
    print(json.dumps({k: v for k, v in r.items()}, default=float))
