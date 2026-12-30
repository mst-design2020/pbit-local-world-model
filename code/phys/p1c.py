"""P1c (plan plans/phys/PLAN_P1c_v1.md): members that keep their previous state.
Each member holds a latched cell xb (its cell at the end of its last correction pulse, time tl).
Between observations it runs freely with kappa*Q_beta.  At an observation it relaxes for a pulse of
length delta (world time) under the pair energy
   C1:  E(x') = -log K_tau(xb, x') - log p(y|x')            (exact propagator, tau = t_obs - tl)
   C2:  E(x') = beta*F(x')/2 + (x'-xb)^2 h^2 / (4 D kappa tau) - log p(y|x')   (short-time propagator)
starting from its current cell; at the pulse end (or at the next observation if that comes first)
the latch is updated only if the pulse completed (a pulse cut short by the next observation
leaves the old latch, so tau keeps counting from it).  With an infinitely long pulse C1 is the exact local step A1 of P1b.
Readouts at each observation (before use): R1 histogram, R2 exponential-window occupancy,
R3 = mean_i K_{t_obs - tl_i}(xb_i, .) (ideal bound).  N -> inf: exact joint (xb, x) propagation."""
import numpy as np
import p1world as pw
from p1b import gen_from_energy, Expm, _gillespie, _seed, smooth

ECLIP = 30.0


def pair_energy(variant, xb, tau, Ef_exp, Ef, lik, kappa, h, D=1.0):
    M = len(lik)
    if variant == 'C1':
        K = Ef_exp.mat(max(tau, 0.0))[xb]
        E = -np.log(K + 1e-300)
    else:
        d = (np.arange(M) - xb) * h
        E = Ef / 2 + d ** 2 / (4 * D * kappa * max(tau, 1e-12))
    E = E - np.log(lik + 1e-300)
    E = E - E.min()
    return np.minimum(E, ECLIP)


def run_C(W, S, N, kappa, beta, delta, Wwin, lams, seed, variant='C1', inf=False, instant=True, prate=1.0, extra=False, ms=(1, 4, 16), sim_probes=False):
    """instant=True (primary, plan 2.2): the pulse takes chip time delta but no world time (the
    correction is fast relative to the world); the latch is set at t_obs.  instant=False: the pulse
    uses world time (secondary): it runs prate times faster than the free run and lasts delta/prate
    of world time, so its member time is the same delta."""
    M = W.M; h = 1.0 / M
    Ef = beta * W.F
    Qf = kappa * gen_from_energy(Ef, h); Ef_exp = Expm(Qf, Ef)
    rng = np.random.default_rng(seed); _seed(seed)
    n = len(S['t']); cells = S['cells']
    rnames = ['R1', 'R2', 'R3'] + (['R4'] + [f'R6m{m}' for m in ms] if extra and not inf else [])
    L = {r: {l: np.empty(n) for l in rnames and lams} for r in rnames}
    if inf:
        p = np.diag(W.pi_c.copy()); tl = 0.0       # joint p[xb, x]; common latch time
        o = W.pi_c.copy()
    else:
        x = rng.choice(M, size=N, p=W.pi_c); xb = x.copy(); tl = np.zeros(N)
        o = np.zeros((N, M))
        for i in range(N): o[i, x[i]] = 1.0
    t_prev = 0.0; pulse = None   # dict: gens per latched cell, t_end
    def latch(t):
        nonlocal p, tl, xb
        if inf:
            p = np.diag(p.sum(0)); tl = t
        else:
            xb = x.copy(); tl[:] = t
    for k in range(n):
        t_obs = S['t'][k]
        # pulse part
        if pulse is not None:
            te = min(pulse['t_end'], t_obs); T = te - t_prev
            if T > 0:
                if inf:
                    ns = max(1, int(np.ceil(T / (Wwin / 32)))); e = np.exp(-(T / ns) / Wwin)
                    Pm = {c: pulse['exp'][c].mat(T / ns) for c in pulse['exp']}
                    for _ in range(ns):
                        pn = np.zeros_like(p)
                        for c in Pm: pn[c] = p[c] @ Pm[c]
                        o = o * e + (1 - e) * 0.5 * (p.sum(0) + pn.sum(0)); p = pn
                else:
                    for i in range(N):
                        x[i] = _gillespie(x[i], pulse['Q'][xb[i]], T, o[i], Wwin, 0)
            if pulse['t_end'] <= t_obs:
                latch(te)          # pulse completed: latch its end state
            # else the pulse was cut by this observation: keep the old latch (plan 2.2)
            t_mid = te; pulse = None
        else:
            t_mid = t_prev
        # free part
        T = t_obs - t_mid
        if T > 0:
            if inf:
                ns = max(1, int(np.ceil(T / (Wwin / 32)))); e = np.exp(-(T / ns) / Wwin)
                Pm = Ef_exp.mat(T / ns)
                for _ in range(ns):
                    pn = p @ Pm
                    o = o * e + (1 - e) * 0.5 * (p.sum(0) + pn.sum(0)); p = pn
            else:
                for i in range(N):
                    x[i] = _gillespie(x[i], Qf, T, o[i], Wwin, 0)
        # readouts
        if inf:
            m = p.sum(0); q = {'R1': m, 'R3': m, 'R2': o / o.sum()}
        else:
            q1 = np.bincount(x, minlength=M) / N
            q2 = o.sum(0); q2 = q2 / q2.sum()
            q3 = np.zeros(M)
            for c in np.unique(xb):
                idx = xb == c
                for tt in np.unique(tl[idx]):
                    q3 += (idx & (tl == tt)).sum() * Ef_exp.mat(t_obs - tt)[c]
            q = {'R1': q1, 'R2': q2, 'R3': q3 / N}
            if extra:
                # R4: short-time-propagator bump from each latch (the C2 coupling without the observation)
                xs = np.arange(M)
                q4 = np.zeros(M)
                for i in range(N):
                    tau = max(t_obs - tl[i], 1e-12)
                    e = -(Ef / 2 + ((xs - xb[i]) * h) ** 2 / (4 * kappa * tau)); e = np.exp(e - e.max())
                    q4 += e / e.sum()
                q['R4'] = q4 / N
                # R6: m free-running probe replicas per member started at its latch (histogram of N*m)
                for m in ms:
                    cnt = np.zeros(M)
                    for i in range(N):
                        if sim_probes:   # simulate each probe chain with Gillespie from the latch (check)
                            for _ in range(m):
                                cnt[_gillespie(int(xb[i]), Qf, t_obs - tl[i], np.zeros(M), Wwin, 0)] += 1
                        else:            # exact draw from the same chain's transition law (equivalent)
                            pr = Ef_exp.mat(t_obs - tl[i])[xb[i]]
                            cnt += np.bincount(rng.choice(M, size=m, p=pr / pr.sum()), minlength=M)
                    q[f'R6m{m}'] = cnt / cnt.sum()
        c0 = cells[k]
        for r in q:
            for l in lams:
                L[r][l][k] = -np.log(smooth(q[r], l)[c0])
        # start pulse: one generator per latched cell
        lik = W.coarse_lik(S['y'][k], S['sigma'])
        lat = range(M) if inf else np.unique(xb)
        Qd, Xd = {}, {}
        for c in lat:
            if inf and p[c].sum() < 1e-14: continue
            tau = t_obs - (tl if inf else tl[xb == c][0])
            E = pair_energy(variant, c, tau, Ef_exp, Ef, lik, kappa, h)
            Qd[c] = kappa * (1.0 if instant else prate) * gen_from_energy(E, h)
            if inf: Xd[c] = Expm(Qd[c], E)
        if instant:
            if inf:
                for c in Xd: p[c] = p[c] @ Xd[c].mat(delta)
            else:
                for i in range(N):
                    x[i] = _gillespie(x[i], Qd[xb[i]], delta, np.zeros(M), Wwin, 0)
            latch(t_obs); pulse = None
        else:
            pulse = dict(Q=Qd, exp=Xd, t_end=t_obs + delta / prate)
        t_prev = t_obs
    return L
