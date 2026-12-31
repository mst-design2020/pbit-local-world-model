"""P1b stage A (plan plans/phys/PLAN_P1b_v2.md + v2.1 notes): ideal ensembles on the M-cell model.
Members are continuous-time Markov chains on the M-cell coarse model (exact Gillespie).
Variants:
  A1p (chip-like, T1 target): free run with generator kappa*Q_beta; at each observation a pulse of
       length delta (world time) under kappa*Q_{beta,y} (energy beta*F - log p(y|.)), then free run.
  A1 : at each observation each member is redrawn from K(x,.)p(y|.)/Z(x), K = exp(kappa*dt*Q).
  A2 : optimal-proposal particle filter (weights Z(x), multinomial resampling), kappa*Q.
Readouts at each observation time (before using it): R1 histogram, R2 exponential-window
occupancy averaged over members, R3 mixture of predictive kernels (ideal bound).
N->inf limits computed exactly by propagating the population distribution."""
import numpy as np
from numba import njit
import p1world as pw


def gen_from_energy(E, h, D=1.0):
    """M-cell reversible nearest-neighbour generator for energy E (units of T_w)."""
    M = len(E); k0 = D / h ** 2
    Q = np.zeros((M, M))
    for i in range(M - 1):
        Q[i, i + 1] = k0 * np.exp(-(E[i + 1] - E[i]) / 2)
        Q[i + 1, i] = k0 * np.exp(-(E[i] - E[i + 1]) / 2)
    Q[np.arange(M), np.arange(M)] = -Q.sum(1)
    return Q


class Expm:
    """exp(tQ) for a reversible Q via symmetric eigendecomposition."""
    def __init__(self, Q, E):
        w = np.exp(-(E - E.min())); w /= w.sum()
        d = np.sqrt(w)
        S = (d[:, None] * Q) / d[None, :]
        S = (S + S.T) / 2
        self.lam, self.V = np.linalg.eigh(S); self.d = d
    def mat(self, t):
        P = (self.V * np.exp(self.lam * t)) @ self.V.T
        P = P / self.d[:, None] * self.d[None, :]
        P = np.clip(P, 0, None); return P / P.sum(1, keepdims=True)


@njit(cache=True)
def _gillespie(x, Q, T, o, Wwin, seed_state):
    """Advance member state x under generator Q for time T; accumulate exponential-window
    occupancy o (length M) exactly.  Returns new state."""
    M = Q.shape[0]
    t = 0.0
    while True:
        rate = -Q[x, x]
        dt = np.random.exponential(1.0 / rate) if rate > 0 else 1e300
        step = min(dt, T - t)
        e = np.exp(-step / Wwin)
        for i in range(M):
            o[i] *= e
        o[x] += 1 - e
        if t + dt >= T:
            return x
        t += dt
        u = np.random.random() * rate; acc = 0.0; nx = x
        for j in range(M):
            if j != x:
                acc += Q[x, j]
                if u < acc:
                    nx = j; break
        x = nx


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


def smooth(q, lam):
    return (1 - lam) * q + lam / len(q)


def run_A1p(W, S, N, kappa, beta, delta, Wwin, lams, seed, inf=False, kappa_pulse=None, ktv=None):
    """Chip-like ensemble. If inf, return the exact N->inf population (R1=R3=population, R2 window)."""
    M = W.M; h = 1.0 / M
    Ef = beta * W.F
    Qf = kappa * gen_from_energy(Ef, h); Ef_exp = Expm(Qf, Ef)
    rng = np.random.default_rng(seed); _seed(seed)
    n = len(S['t']); cells = S['cells']
    L = {r: {l: np.empty(n) for l in lams} for r in ('R1', 'R2', 'R3')}
    if inf:
        p = W.pi_c.copy(); o = p.copy()
    else:
        x = rng.choice(M, size=N, p=W.pi_c); o = np.zeros((N, M))
        for i in range(N): o[i, x[i]] = 1.0
        anchor = x.copy(); anchor_t = 0.0   # for R3
    t_prev = 0.0; pulse = None   # (Qy, Ey_exp, t_end)
    for k in range(n):
        t_obs = S['t'][k]
        # segments between t_prev and t_obs: pulse part then free part
        segs = []
        if pulse is not None and pulse[2] > t_prev:
            te = min(pulse[2], t_obs); segs.append((pulse[0], pulse[1], te - t_prev)); t_mid = te
        else:
            t_mid = t_prev
        if t_obs > t_mid: segs.append((Qf, Ef_exp, t_obs - t_mid))
        if inf:
            for Qs, Es, T in segs:
                ns = max(1, int(np.ceil(T / (Wwin / 32))))   # trapezoid, W/32 sub-steps (numerical, not exact)
                Pm = Es.mat(T / ns); e = np.exp(-(T / ns) / Wwin)
                for _ in range(ns):
                    pn = p @ Pm
                    o = o * e + (1 - e) * 0.5 * (p + pn); p = pn
            q = {'R1': p, 'R3': p, 'R2': o / o.sum()}
        else:
            for Qs, Es, T in segs:
                for i in range(N):
                    x[i] = _gillespie(x[i], Qs, T, o[i], Wwin, 0)
            q1 = np.bincount(x, minlength=M) / N
            q2 = o.sum(0); q2 = q2 / q2.sum()
            # R3: kernel from each member's cell at the last observation, through the pulse
            # part (pulse generator) and then the free part
            dtk = t_obs - anchor_t
            if pulse is None:
                Pc = Ef_exp.mat(dtk)
            else:
                tp = min(delta, dtk)
                Pc = pulse[1].mat(tp) @ Ef_exp.mat(dtk - tp)
            q3 = np.bincount(anchor, minlength=M) @ Pc
            q = {'R1': q1, 'R2': q2, 'R3': q3 / N}
        c = cells[k]
        for r in q:
            for l in lams:
                L[r][l][k] = -np.log(smooth(q[r], l)[c])
        # start pulse
        lik = W.coarse_lik(S['y'][k], S['sigma'])
        Ey = Ef - np.log(lik + 1e-300)
        kp = kappa if kappa_pulse is None else kappa_pulse
        Qy = kp * gen_from_energy(Ey, h); Ey_exp = Expm(Qy, Ey)
        pulse = (Qy, Ey_exp, t_obs + delta)
        if ktv is not None and inf:
            # direct kernel error (plan 9.7): finite pulse vs exact local conditional at the same length
            A = Ey_exp.mat(delta)
            Bk = (Expm(kp * gen_from_energy(Ef, h), Ef).mat(delta)) * lik[None, :]
            Bk = Bk / Bk.sum(1, keepdims=True)
            ktv.append(float(q['R1'] @ (0.5 * np.abs(A - Bk).sum(1))))
        if not inf:
            anchor = x.copy(); anchor_t = t_obs
        t_prev = t_obs
    return L


def run_A1_A2(W, S, N, kappa, beta, lams, seed, variant, inf=False):
    """A1 (local proposal, no weights) or A2 (optimal-proposal PF with weights + resampling)."""
    M = W.M; h = 1.0 / M; Ef = beta * W.F
    Ex = Expm(kappa * gen_from_energy(Ef, h), Ef)
    rng = np.random.default_rng(seed)
    n = len(S['t']); cells = S['cells']
    L = {r: {l: np.empty(n) for l in lams} for r in ('R1', 'R3')}
    if inf:
        p = W.pi_c.copy()
    else:
        x = rng.choice(M, size=N, p=W.pi_c)
    for k in range(n):
        K = Ex.mat(S['dts'][k])
        lik = W.coarse_lik(S['y'][k], S['sigma'])
        if inf:
            pred = p @ K
            q = {'R1': pred, 'R3': pred}
        else:
            q3 = K[x].mean(0)
            # R1: members propagated to the observation time (one draw each)
            cum = np.cumsum(K[x], 1); u = rng.random(N)[:, None]
            xp = np.minimum((u > cum).sum(1), M - 1)
            q = {'R1': np.bincount(xp, minlength=M) / N, 'R3': q3}
        c = cells[k]
        for r in q:
            for l in lams:
                L[r][l][k] = -np.log(smooth(q[r], l)[c])
        if inf:
            if variant == 'A1':
                Z = K @ lik
                p = ((p / Z)[:, None] * K * lik[None, :]).sum(0)
            else:
                p = pred * lik
            p = p / p.sum()
        else:
            prop = K[x] * lik[None, :]; Z = prop.sum(1)
            if variant == 'A2':
                w = Z / Z.sum(); x = rng.choice(x, size=N, p=w)
                prop = K[x] * lik[None, :]; Z = prop.sum(1)
            cum = np.cumsum(prop / Z[:, None], 1); u = rng.random(N)[:, None]
            x = np.minimum((u > cum).sum(1), M - 1)
    return L
