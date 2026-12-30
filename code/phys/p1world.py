"""P1 world, exact filters and model-free baselines (plan plans/phys/PLAN_P1_v2_5.md).

World: overdamped diffusion on [0,1] with reflecting walls, discretised as a
continuous-time Markov chain on NF fine cells (detailed balance w.r.t. exp(-U/T_w)).
The fine chain *is* the world, so the fine filter is exact (CEIL_F).
Coarse model on M cells (CEIL_M, FLOOR, chip energy) from the coarse free energy.
All problem-definition constants are in DEFAULTS and are listed in the plan (sec. 8).
"""
import numpy as np

DEFAULTS = dict(NF=256, M=32, T_w=1.0, D=1.0, K_wells=3, depth_lo=1.0, depth_hi=3.0,
                width=0.05, centre_lo=0.1, centre_hi=0.9,
                regimes={'sparse': dict(obs_per_tauw=1.0, sigma=0.10),
                         'dense': dict(obs_per_tauw=10.0, sigma=1.0 / 32)})


def landscape(seed, NF, P=DEFAULTS):
    rng = np.random.default_rng(seed)
    x = (np.arange(NF) + 0.5) / NF
    U = np.zeros(NF)
    for _ in range(P['K_wells']):
        a = rng.uniform(P['depth_lo'], P['depth_hi'])
        c = rng.uniform(P['centre_lo'], P['centre_hi'])
        U -= a * np.exp(-(x - c) ** 2 / (2 * P['width'] ** 2))
    return x, U


def chain(U, h, D=1.0, T=1.0):
    """Reversible nearest-neighbour generator; returns spectral pieces."""
    n = len(U)
    k0 = D / h ** 2
    up = k0 * np.exp(-(U[1:] - U[:-1]) / (2 * T))     # i -> i+1
    dn = k0 * np.exp(-(U[:-1] - U[1:]) / (2 * T))     # i+1 -> i
    pi = np.exp(-(U - U.min()) / T); pi /= pi.sum()
    # symmetrised generator S = Pi^{1/2} Q Pi^{-1/2}
    S = np.zeros((n, n))
    off = up * np.sqrt(pi[:-1] / pi[1:])               # = sqrt(up*dn)
    S[np.arange(n - 1), np.arange(1, n)] = off
    S[np.arange(1, n), np.arange(n - 1)] = off
    out = np.zeros(n); out[:-1] += up; out[1:] += dn
    S[np.arange(n), np.arange(n)] = -out
    lam, V = np.linalg.eigh(S)
    return dict(pi=pi, lam=lam, V=V, sq=np.sqrt(pi))


def propagate(p, C, dt):
    """Row vector p(t+dt) = p(t) exp(Q dt) via the symmetric decomposition."""
    a = (p / C['sq']) @ C['V']
    a *= np.exp(C['lam'] * dt)
    out = (C['V'] @ a) * C['sq']
    out = np.clip(out, 0, None)
    return out / out.sum()


def int_autocorr(C, f):
    """Integrated autocorrelation time of f(state) under the chain (exact)."""
    fc = f - (C['pi'] * f).sum()
    a = (fc * C['sq']) @ C['V']
    lam = C['lam']
    keep = lam < -1e-12 * abs(lam).max()
    var = (a[keep] ** 2).sum()
    return (a[keep] ** 2 / -lam[keep]).sum() / var, -np.sort(lam)[1]


class World:
    def __init__(self, seed, P=DEFAULTS, NF=None, M=None):
        self.P = P
        self.NF = NF or P['NF']; self.M = M or P['M']
        self.x, self.U = landscape(seed, self.NF, P)
        self.C = chain(self.U, 1.0 / self.NF, P['D'], P['T_w'])
        self.cell = (np.arange(self.NF) * self.M) // self.NF          # fine -> coarse
        piF = self.C['pi']
        self.pi_c = np.bincount(self.cell, piF, self.M)
        self.F = -np.log(self.pi_c)                                   # coarse free energy (T_w=1 units)
        self.tau_w, _ = int_autocorr(self.C, self.cell.astype(float))
        self.Cc = chain(self.F * P['T_w'], 1.0 / self.M, P['D'], P['T_w'])

    def coarse_lik(self, y, sigma):
        lf = np.exp(-(y - self.x) ** 2 / (2 * sigma ** 2))
        num = np.bincount(self.cell, lf * self.C['pi'], self.M)
        return num / self.pi_c                                        # p(y|cell) up to a constant

    def simulate(self, n_obs, regime, rng):
        """Hidden fine states and observations at Poisson times."""
        R = self.P['regimes'][regime]
        tau_obs = self.tau_w / R['obs_per_tauw']
        dts = rng.exponential(tau_obs, n_obs)
        t = np.cumsum(dts)
        xs = np.empty(n_obs, int)
        j = rng.choice(self.NF, p=self.C['pi'])
        for k in range(n_obs):
            e = np.zeros(self.NF); e[j] = 1.0
            j = rng.choice(self.NF, p=propagate(e, self.C, dts[k]))
            xs[k] = j
        y = self.x[xs] + rng.normal(0, R['sigma'], n_obs)
        return dict(t=t, dts=dts, xs=xs, cells=self.cell[xs], y=y, sigma=R['sigma'], tau_obs=tau_obs)


def smooth(q, lam):
    return (1 - lam) * q + lam / len(q)


def run_filters(W, S, lams=(1e-3,)):
    """Predictive coarse distributions at each observation time (before using y_k)
    for CEIL_F, CEIL_M, FLOOR, PRIOR_LAST.  Returns log loss arrays per lambda."""
    n = len(S['t']); M = W.M
    pF = W.C['pi'].copy(); pM = W.pi_c.copy()
    out = {a: {l: np.empty(n) for l in lams} for a in ('CEIL_F', 'CEIL_M', 'FLOOR', 'PRIOR_LAST')}
    prev_lik = None
    for k in range(n):
        pF = propagate(pF, W.C, S['dts'][k]); pM = propagate(pM, W.Cc, S['dts'][k])
        qF = np.bincount(W.cell, pF, M)
        qPL = W.pi_c * prev_lik if prev_lik is not None else W.pi_c.copy()
        qPL = qPL / qPL.sum()
        c = S['cells'][k]
        for l in lams:
            out['CEIL_F'][l][k] = -np.log(smooth(qF, l)[c])
            out['CEIL_M'][l][k] = -np.log(smooth(pM, l)[c])
            out['FLOOR'][l][k] = -np.log(smooth(W.pi_c, l)[c])
            out['PRIOR_LAST'][l][k] = -np.log(smooth(qPL, l)[c])
        y = S['y'][k]
        lf = np.exp(-(y - W.x) ** 2 / (2 * S['sigma'] ** 2))
        pF = pF * lf; pF /= pF.sum()
        lc = W.coarse_lik(y, S['sigma'])
        pM = pM * lc; pM /= pM.sum()
        prev_lik = lc
    return out


def run_expf(W, S, tau_b, Wwin, lams=(1e-3,), beta_c=1.0, nsub=32):
    """Exponential-forgetting filter q ∝ exp(-beta_c F + sum_k l_k e^{-(t-t_k)/tau_b}),
    passed through the same exponential readout window Wwin.  With tau_b = tau_w this is
    the infinite-speed limit of the chip (EXPF_tw); tuned tau_b gives EXPF_opt."""
    n = len(S['t']); M = W.M
    base = -beta_c * W.F
    bias = np.zeros(M)
    def dist(b):
        z = base + b; z = np.exp(z - z.max()); return z / z.sum()
    o = dist(bias)            # window average starts at the current distribution
    out = {l: np.empty(n) for l in lams}
    for k in range(n):
        dt = S['dts'][k]; h = dt / nsub
        for s in range(nsub):           # midpoint rule over each sub-interval
            bm = bias * np.exp(-(s + 0.5) * h / tau_b)
            e = np.exp(-h / Wwin)
            o = o * e + (1 - e) * dist(bm)
        bias = bias * np.exp(-dt / tau_b)
        c = S['cells'][k]
        for l in lams:
            out[l][k] = -np.log(smooth(o / o.sum(), l)[c])
        lc = np.log(W.coarse_lik(S['y'][k], S['sigma']) + 1e-300)
        bias = bias + (lc - lc.max())
    return out
