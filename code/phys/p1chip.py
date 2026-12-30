"""P1 chip: M p-bits, E(s) = A (sum s - 1)^2 - B sum_adj s_i s_{i+1} - sum h_i s_i,
h_i = -beta_c F_i + c (c so that sum exp(h) = M) + observation bias b_i(t).
Asynchronous heat-bath (Glauber) dynamics, each bit has a Poisson clock of rate r;
simulated rejection-free (kinetic Monte Carlo): bit i flips at rate r*sigmoid(-dE_i).
Observation bias: at t_k add l_i(y_k) - max l; decays as exp(-(t-t_k)/tau_b); applied
piecewise constant on steps of tau_b/nstep (midpoint value).  Readout: exponential window W
over one-hot time only (plan 11.3, 13.1)."""
import numpy as np
from numba import njit


@njit(cache=True)
def _rates(s, h, A, B, r, rate):
    M = s.shape[0]
    n = 0
    for i in range(M):
        n += s[i]
    tot = 0.0
    for i in range(M):
        nb = 0
        if i > 0: nb += s[i - 1]
        if i < M - 1: nb += s[i + 1]
        if s[i] == 0:
            dE = A * (2 * n - 1) - B * nb - h[i]
        else:
            dE = -(A * (2 * (n - 1) - 1) - B * nb - h[i])
        x = -dE
        if x >= 0:
            p = 1.0 / (1.0 + np.exp(-x))
        else:
            ex = np.exp(x); p = ex / (1.0 + ex)
        rate[i] = r * p
        tot += rate[i]
    return tot


@njit(cache=True)
def _advance(s, o, wsum, dt, Wwin):
    e = np.exp(-dt / Wwin)
    for i in range(o.shape[0]):
        o[i] *= e
    wsum[0] *= e
    n = 0; idx = -1
    for i in range(s.shape[0]):
        if s[i] == 1:
            n += 1; idx = i
    if n == 1:
        o[idx] += 1 - e
        wsum[0] += 1 - e


@njit(cache=True)
def run_chip(h0, A, B, r, tau_b, Wwin, obs_t, obs_l, true_c, lams, pi, nstep, seed, s0):
    """obs_l[k] = normalised log-likelihood vector of observation k (added after evaluation at t_k).
    Returns losses[n_lam, n_obs], zero-occupancy flags, non-one-hot time fraction, flips."""
    np.random.seed(seed)
    M = h0.shape[0]
    s = s0.copy()
    bias = np.zeros(M); h = h0.copy()
    rate = np.zeros(M)
    o = np.zeros(M); wsum = np.zeros(1)
    n_obs = obs_t.shape[0]
    losses = np.zeros((lams.shape[0], n_obs)); zero = np.zeros(n_obs)
    t = 0.0; flips = 0; t_non = 0.0
    dtb = tau_b / nstep
    k = 0
    next_b = dtb
    # bias over current step uses midpoint decay factor
    mid = np.exp(-0.5 * dtb / tau_b); stepf = np.exp(-dtb / tau_b)
    for i in range(M): h[i] = h0[i] + bias[i] * mid
    tot = _rates(s, h, A, B, r, rate)
    while k < n_obs:
        bound = min(next_b, obs_t[k])
        dt = np.random.exponential(1.0 / tot) if tot > 0 else 1e300
        if t + dt < bound:
            nn = 0
            for i in range(M): nn += s[i]
            if nn != 1: t_non += dt
            _advance(s, o, wsum, dt, Wwin)
            t += dt
            u = np.random.random() * tot; acc = 0.0; j = M - 1
            for i in range(M):
                acc += rate[i]
                if u < acc:
                    j = i; break
            s[j] = 1 - s[j]; flips += 1
            tot = _rates(s, h, A, B, r, rate)
            continue
        nn = 0
        for i in range(M): nn += s[i]
        if nn != 1: t_non += bound - t
        _advance(s, o, wsum, bound - t, Wwin)
        t = bound
        if bound == obs_t[k]:
            # evaluate before using observation k
            c = true_c[k]
            if wsum[0] > 0:
                q = o[c] / wsum[0]
            else:
                q = pi[c]
            zero[k] = 1.0 if q == 0.0 else 0.0
            for a in range(lams.shape[0]):
                losses[a, k] = -np.log((1 - lams[a]) * q + lams[a] / M)
            # bias at time t (exact decay since last step boundary)
            frac = (t - (next_b - dtb)) / tau_b
            for i in range(M):
                bias[i] = bias[i] * np.exp(-frac) + obs_l[k, i]
            # restart bias step at t
            next_b = t + dtb
            k += 1
        else:
            for i in range(M): bias[i] *= stepf
            next_b += dtb
        for i in range(M): h[i] = h0[i] + bias[i] * mid
        tot = _rates(s, h, A, B, r, rate)
    return losses, zero, t_non / max(t, 1e-300), flips


@njit(cache=True)
def trajectory_tau(h0, A, B, r, T, seed, s0, dt_samp):
    """Uncensored chip without observations: integrated autocorrelation of the active-cell
    index (held at last one-hot value), from a trajectory sampled every dt_samp."""
    np.random.seed(seed)
    M = h0.shape[0]; s = s0.copy(); rate = np.zeros(M)
    tot = _rates(s, h0, A, B, r, rate)
    nsamp = int(T / dt_samp); xs = np.zeros(nsamp)
    idx = 0
    for i in range(M):
        if s[i] == 1: idx = i
    t = 0.0; ns = 0; next_s = 0.0
    while ns < nsamp:
        dt = np.random.exponential(1.0 / tot)
        while next_s < t + dt and ns < nsamp:
            xs[ns] = idx; ns += 1; next_s += dt_samp
        t += dt
        u = np.random.random() * tot; acc = 0.0; j = M - 1
        for i in range(M):
            acc += rate[i]
            if u < acc:
                j = i; break
        s[j] = 1 - s[j]
        n = 0; last = -1
        for i in range(M):
            if s[i] == 1:
                n += 1; last = i
        if n == 1: idx = last
        tot = _rates(s, h0, A, B, r, rate)
    return xs


def base_field(F, beta_c=1.0):
    z = -beta_c * F
    c = np.log(len(F)) - (z.max() + np.log(np.exp(z - z.max()).sum()))
    return z + c
