"""PLAN P4b v4.6 section 2: latched, Poisson-clocked heat-bath p-bit cells, simulated exactly (Gillespie),
and the H1 bootstrap PF with only the propagation step replaced by the cell network.

Units inside the cell simulator: tau_c = 1 (sampler correlation time), tau = r (mean clock gap).
Sampler: telegraph process with r_up = p / tau_c, r_down = (1 - p) / tau_c, p = sigmoid(2 beta h_i),
h_i = sum of the 4 neighbours' latched outputs.  Clock: per-cell Poisson process of rate 1/tau (or, as a secondary,
a renewal clock with dwell means a and 2a, a = 2 tau / 3).  Latch: takes the sampler value at each clock event.
World time t takes chip time t (tau + tau_c) (k0_eff = 1/(tau + tau_c)).
Write-back after resampling: sampler and latch both set to the written state; then a settle of 3 tau_c with clocks
gated (sampler only) before the next propagation.
Ideal control (mode 0): per-cell Poisson clocks of rate k0 = 1 in world time, fresh heat-bath draw at each tick.
"""
import os, sys
import numpy as np
from numba import njit
sys.path.insert(0, os.path.dirname(__file__)); import h1

SETTLE = 3.0


@njit(cache=True)
def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


@njit(cache=True)
def _settle(X, Lt, C, nb, beta, T, r, asym, cnt):
    """Sampler-only dynamics for chip time T (detectors masked, latches fixed). cnt[2] += sampler transitions.
    With the renewal (asymmetric) clock the clock MTJ keeps switching during the settle without latch capture."""
    n = X.shape[0]
    rates = np.empty(n)
    if asym:
        a = 2.0 * r / 3.0
        for i in range(n):
            tc = 0.0
            while True:
                tc += -np.log(1.0 - np.random.random()) * (a if C[i] > 0 else 2.0 * a)
                if tc > T:
                    break
                C[i] = -C[i]
    for i in range(n):
        p = _sig(2.0 * beta * (Lt[nb[i, 0]] + Lt[nb[i, 1]] + Lt[nb[i, 2]] + Lt[nb[i, 3]]))
        rates[i] = p if X[i] < 0 else 1.0 - p
    t = 0.0
    while True:
        R = 0.0
        for i in range(n):
            R += rates[i]
        t += -np.log(1.0 - np.random.random()) / R
        if t > T:
            return
        u = np.random.random() * R; acc = 0.0; j = n - 1
        for i in range(n):
            acc += rates[i]
            if u < acc:
                j = i; break
        X[j] = -X[j]; cnt[2] += 1
        rates[j] = 1.0 - rates[j]


@njit(cache=True)
def _propagate_cells(X, Lt, C, nb, beta, r, T, asym, cnt):
    """Clocks and samplers for chip time T. X sampler, Lt latch, C clock state (for the renewal clock).
    cnt: [clock events, latch changes, sampler transitions]."""
    n = X.shape[0]
    srate = np.empty(n); crate = np.empty(n)
    a = 2.0 * r / 3.0
    for i in range(n):
        p = _sig(2.0 * beta * (Lt[nb[i, 0]] + Lt[nb[i, 1]] + Lt[nb[i, 2]] + Lt[nb[i, 3]]))
        srate[i] = p if X[i] < 0 else 1.0 - p
        if asym:
            crate[i] = 1.0 / a if C[i] > 0 else 1.0 / (2.0 * a)
        else:
            crate[i] = 1.0 / r
    t = 0.0
    while True:
        R = 0.0
        for i in range(n):
            R += srate[i] + crate[i]
        t += -np.log(1.0 - np.random.random()) / R
        if t > T:
            return
        u = np.random.random() * R; acc = 0.0; j = -1; kind = 0
        for i in range(n):
            acc += srate[i]
            if u < acc:
                j = i; kind = 0; break
            acc += crate[i]
            if u < acc:
                j = i; kind = 1; break
        if j < 0:
            j = n - 1; kind = 1
        if kind == 0:
            X[j] = -X[j]; cnt[2] += 1
            srate[j] = 1.0 - srate[j]
        else:
            cnt[0] += 1
            if asym:
                C[j] = -C[j]
                crate[j] = 1.0 / a if C[j] > 0 else 1.0 / (2.0 * a)
            if Lt[j] != X[j]:
                Lt[j] = X[j]; cnt[1] += 1
                for k in range(4):
                    m = nb[j, k]
                    p = _sig(2.0 * beta * (Lt[nb[m, 0]] + Lt[nb[m, 1]] + Lt[nb[m, 2]] + Lt[nb[m, 3]]))
                    srate[m] = p if X[m] < 0 else 1.0 - p


@njit(cache=True)
def _propagate_ideal(Lt, nb, beta, T, cnt):
    """Ideal control: per-cell Poisson clocks of rate 1 (world time T), fresh heat-bath draw at each tick."""
    n = Lt.shape[0]
    t = 0.0
    while True:
        t += -np.log(1.0 - np.random.random()) / n
        if t > T:
            return
        i = int(np.random.random() * n)
        cnt[0] += 1
        p = _sig(2.0 * beta * (Lt[nb[i, 0]] + Lt[nb[i, 1]] + Lt[nb[i, 2]] + Lt[nb[i, 3]]))
        v = 1 if np.random.random() < p else -1
        if v != Lt[i]:
            Lt[i] = v; cnt[1] += 1


@njit(cache=True)
def _gap_all(XS, LS, CS, nb, beta, r, gap, mode, asym, seedbase, cnt):
    """One inter-observation gap for all N networks. mode 0 ideal, 1 cells. cnt accumulates over networks."""
    np.random.seed(seedbase)
    N = LS.shape[0]
    for a in range(N):
        if mode == 0:
            _propagate_ideal(LS[a], nb, beta, gap, cnt)
        else:
            _settle(XS[a], LS[a], CS[a], nb, beta, SETTLE, r, asym, cnt)
            _propagate_cells(XS[a], LS[a], CS[a], nb, beta, r, gap * (r + 1.0), asym, cnt)


def run_pf_cells(W, N, seed, r, mode=1, asym=False, S0=None, counters=False):
    """H1 bootstrap PF (same scoring as h1.run_pf) with the propagation replaced by the cell network."""
    rng = np.random.default_rng([seed, 1])
    n, q, sens, nb, beta = W['n'], W['q'], W['sens'], W['nb'], W['beta']
    hid = h1.hidden_sites(W)
    if S0 is None:
        S0 = h1.all_states(n)
    pi = h1.stationary(S0, nb, beta)
    init = np.random.default_rng([seed, 0]).choice(len(pi), size=max(N, h1.NMAX), p=pi)[:N]
    LS = S0[init].astype(np.int64).copy(); XS = LS.copy()
    CS = np.where(np.random.default_rng([seed, 2]).random((N, n)) < 0.5, 1, -1).astype(np.int64)
    tp = 0.0
    Ls, Lh, MG = [], [], []
    per = [] if counters else None
    for k in range(len(W['t'])):
        gap = W['t'][k] - tp; tp = W['t'][k]
        cnt = np.zeros(3, np.int64)
        _gap_all(XS, LS, CS, nb, beta, float(r), gap, mode, asym, int(rng.integers(2 ** 31 - 1)), cnt)
        y = W['y'][k]
        lik = np.prod(np.where(LS[:, sens] == y[None, :], 1 - q, q), axis=1)
        pred = lik.mean(); Ls.append(-np.log(pred))
        w = lik / lik.sum()
        tr = W['truth'][k][hid] > 0
        Wp = (w[:, None] * (LS[:, hid] > 0)).sum(0)
        pc = (N * Wp + 0.5) / (N + 1)
        MG.append(pc)
        Lh.append(float(np.mean(-np.log(np.where(tr, pc, 1 - pc)))))
        cs = np.cumsum(w); cs[-1] = 1.0
        u = (rng.random() + np.arange(N)) / N
        idx = np.searchsorted(cs, u)
        newL = LS[idx].copy()
        if counters:
            diff = newL != LS
            written = int(np.sum(np.any(diff, axis=1)))
            per.append((gap, int(cnt[0]), int(cnt[1]), int(cnt[2]), written, int(diff.sum())))   # last: Hamming bits
        LS = newL; XS = newL.copy()          # write-back: latch and sampler both set
    out = dict(s=np.array(Ls), h=np.array(Lh), marg_h=np.array(MG))
    if counters:
        out['per_obs'] = np.array(per)
    return out


# ---------------------------------------------------------------- unit test (plan section 2)
@njit(cache=True)
def _single_cell(p, r, T, seed):
    """One cell with fixed bias p (tau_c = 1, tau = r). Returns (latch flips, sampler transitions, time)."""
    np.random.seed(seed)
    x = 1 if np.random.random() < p else -1
    L = x; t = 0.0; lf = 0; st = 0
    rc = 1.0 / r
    while True:
        rs = p if x < 0 else 1.0 - p
        R = rs + rc
        t += -np.log(1.0 - np.random.random()) / R
        if t > T:
            return lf, st
        if np.random.random() * R < rs:
            x = -x; st += 1
        else:
            if L != x:
                L = x; lf += 1


def unit_test(T=2e7):
    """Per-site heat-bath rate (from latch flips / (2p(1-p))) within 1% of 1/(tau + tau_c); sampler transition
    rate within 1% of 2p(1-p)/tau_c.  Fixed neighbours."""
    res = []
    for r in (1, 3, 10, 30, 100):
        for p in (0.1, 0.5, 0.9):
            lf, st = _single_cell(p, float(r), T, 12345 + r)
            k_eff = lf / T / (2 * p * (1 - p)); k_th = 1.0 / (r + 1.0)
            s_rate = st / T; s_th = 2 * p * (1 - p)
            res.append(dict(r=r, p=p, k_eff=k_eff, k_theory=k_th, rel_err_k=k_eff / k_th - 1,
                            sampler_rate=s_rate, sampler_theory=s_th, rel_err_s=s_rate / s_th - 1))
    ok = all(abs(x['rel_err_k']) < 0.01 and abs(x['rel_err_s']) < 0.01 for x in res)
    return dict(pass_=ok, rows=res)


if __name__ == '__main__':
    import json
    U = unit_test()
    json.dump(U, open('results/phys/p4b_unit_test.json', 'w'), indent=1)
    print('unit test pass:', U['pass_'])
    for x in U['rows']:
        print(x['r'], x['p'], round(x['rel_err_k'], 4), round(x['rel_err_s'], 4))
