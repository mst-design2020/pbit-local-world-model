"""TS1 runner: one instance (size n, condition, instance seed) x repeats x all methods,
with common random numbers (same true world, same observation-noise sequence per repeat).

usage: python ts1run.py n snr J inst rep_from rep_to out.json [cond=main] [methods=all]
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ts1core import (make_grid, dijkstra_path, gibbs_k, cftp, sweep, enumerate_states,
                     pair_list, exact_logp, obs_field, ColumnJT, sigmoid)
from ts1methods import sw_sweep, map_graphcut, pm_costs, mean_field

T_DAYS = int(os.environ.get('TS_T_DAYS', '300'))   # screen TS1s uses 1000
SNR = {'hi': (1.0, 0.5), 'lo': (0.3, 1.5), 'mid': (0.5, 1.0)}   # 'mid' added for screen TS1s
KS = [1, 2, 4, 8, 16, 32]
GR_SAMPLES = 32   # marginals for GR on 8x8/16x16 = mean of 32 exact (CFTP) samples
H_PRIOR_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'h_prior.json')


def prior_h(n, J):
    """h giving prior marginal congestion probability 0.3 (computed once by ts1_hprior.py)."""
    d = json.load(open(H_PRIOR_FILE))
    return d['%d_%g' % (n, J)]


def make_instance(n, J, inst, cond):
    g = make_grid(n)
    E = g['E']
    rs = np.random.RandomState(10_000 + inst)
    t0 = rs.uniform(1.0, 2.0, E)
    h = prior_h(n, J)
    Jt, ht = J, h
    if cond == 'misspec':
        Jt, ht = J * 0.5, h + 0.5
    np.random.seed(20_000 + inst)
    ops = np.zeros(5, np.int64)
    if cond == 'nonising':
        # thresholded smooth Gaussian field on edge midpoints, same marginal 0.3
        mid = np.array([[(u // n + v // n) / 2.0, (u % n + v % n) / 2.0] for u, v in g['edges']])
        D = ((mid[:, None, :] - mid[None, :, :]) ** 2).sum(-1)
        C = np.exp(-D / (2 * 1.5 ** 2)) + 1e-8 * np.eye(E)
        z = np.linalg.cholesky(C) @ rs.normal(size=E)
        xt = (z > np.quantile(z, 0.7)).astype(np.int8)
    else:
        xt, _, _ = cftp(np.full(E, ht), Jt, g['ptr'], g['idx'], g['order'], ops)
    return g, t0, h, xt


def run_rep(g, t0, h, J, a, s, xtrue0, rep, methods, cond, jt=None, X=None, P=None):
    E, V = g['E'], g['n'] ** 2
    ptr, idx, order = g['ptr'], g['idx'], g['order']
    pairs = pair_list(g) if P is None else P
    deg = np.diff(ptr).astype(np.float64)
    rs = np.random.RandomState(30_000 + rep)
    noise = rs.normal(0, s, (T_DAYS, E))
    rho = 0.02
    # true world sequence (nonstationary: fraction rho of edges get one prior heat-bath update per day)
    xs = [xtrue0.copy()]
    if cond == 'nonstat':
        np.random.seed(40_000 + rep)
        x = xtrue0.copy()
        hv = np.full(E, h)
        for t in range(1, T_DAYS):
            for e in range(E):
                if rs.random_sample() < rho:
                    f = hv[e] + J * x[idx[ptr[e]:ptr[e + 1]]].sum()
                    x[e] = 1 if rs.random_sample() < sigmoid(f) else 0
            xs.append(x.copy())
    out = {}
    aptr, anode, aedge, src, dst = g['aptr'], g['anode'], g['aedge'], g['src'], g['dst']

    def path(w):
        return dijkstra_path(w, aptr, anode, aedge, src, dst, V)

    for mname in methods:
        np.random.seed(50_000 + rep * 97 + sum(ord(ch) * (i + 1) for i, ch in enumerate(mname)) % 9973)
        ops = np.zeros(5, np.int64)
        H = np.full(E, h, dtype=np.float64)
        decay = (1.0 - rho) if (cond == 'nonstat' and mname.endswith('_dk')) else 1.0
        base = mname[:-3] if mname.endswith('_dk') else mname
        Hobs = np.zeros(E)
        regret = np.zeros(T_DAYS)
        Tco = []
        state = {}
        x = None
        t1 = time.time()
        for t in range(T_DAYS):
            xt = xs[t] if cond == 'nonstat' else xs[0]
            mu = t0 * (1.0 + a * xt)
            H = h + Hobs
            if base == 'OR':
                xs_ = xt
            elif base == 'EX':
                if g['n'] == 3:
                    p = exact_logp(X, pairs, H, J)
                    xs_ = X[np.random.choice(len(p), p=p)]
                    ops[0] += X.shape[0] * (E + pairs.shape[0]); ops[3] += X.shape[0]; ops[1] += 1
                else:
                    _, smp = jt.run(H, J, 1, rng=np.random)
                    xs_ = smp[0]
                    ops[0] += jt.ops_per_round; ops[3] += jt.ops_per_round // 6
            elif base == 'PCFTP':
                xs_, Tc, _ = cftp(H, J, ptr, idx, order, ops)
                Tco.append(int(Tc))
            elif base == 'PWARM':
                if x is None:
                    x, Tc, _ = cftp(H, J, ptr, idx, order, ops)
                    state['k'] = Tc
                else:
                    gibbs_k(x, H, J, ptr, idx, order, int(state['k']), ops)
                xs_ = x.copy()
                _, Tc, _ = cftp(H, J, ptr, idx, order, ops)   # measure coalescence for tomorrow
                state['k'] = Tc
                Tco.append(int(Tc))
            elif base.startswith('G') and base[1:].isdigit():
                k = int(base[1:])
                if x is None:
                    x = np.zeros(E, np.int8)
                gibbs_k(x, H, J, ptr, idx, order, k, ops)
                xs_ = x.copy()
            elif base.startswith('SW') and base[2:].isdigit():
                k = int(base[2:])
                if x is None:
                    x = np.zeros(E, np.int8)
                for _ in range(k):
                    sw_sweep(x, H, J, pairs, deg, ops)
                xs_ = x.copy()
            elif base == 'PM':
                gam = np.random.logistic(size=E)
                ops[1] += 2 * E; ops[3] += 2 * E
                xs_ = map_graphcut(pm_costs(H, J, pairs, gam), J, pairs, ops)
            elif base.startswith('ENS'):
                M = int(base[3:])
                if 'Hm' not in state:
                    state['Hm'] = h + np.random.logistic(size=(M, E))
                    ops[1] += 2 * M * E; ops[3] += 2 * M * E
                m = np.random.randint(M); ops[1] += 1
                xs_ = map_graphcut(pm_costs(state['Hm'][m].copy(), J, pairs, np.zeros(E)), J, pairs, ops)
            elif base == 'IND':
                pe = 1.0 / (1.0 + np.exp(-np.clip(H, -50, 50)))
                xs_ = (np.random.random(E) < pe).astype(np.int8)
                ops[3] += E; ops[1] += E; ops[2] += E
            elif base == 'MF':
                if 'q' not in state:
                    state['q'] = np.full(E, 0.5)
                mean_field(state['q'], H, J, ptr, idx, order, ops)
                xs_ = (np.random.random(E) < state['q']).astype(np.int8)
                ops[1] += E; ops[2] += E
            elif base.startswith('SMC'):
                M = int(base[3:])
                if 'parts' not in state:
                    parts = np.zeros((M, E), np.int8)
                    for i in range(M):
                        parts[i], _, _ = cftp(np.full(E, h), J, ptr, idx, order, ops)
                    state['parts'] = parts
                    state['lw'] = np.zeros(M)
                lw = state['lw']; parts = state['parts']
                wv = np.exp(lw - lw.max()); wv /= wv.sum()
                ops[3] += M; ops[0] += 2 * M
                ess = 1.0 / (wv ** 2).sum()
                if ess < M / 2.0:
                    u0 = np.random.random() / M; ops[1] += 1
                    cs = np.cumsum(wv)
                    ii = np.searchsorted(cs, u0 + np.arange(M) / M)
                    ii = np.minimum(ii, M - 1)
                    parts = parts[ii].copy(); ops[2] += 2 * M; ops[4] += M * E
                    for i in range(M):
                        gibbs_k(parts[i], H, J, ptr, idx, order, 1, ops)
                    lw = np.zeros(M)
                    wv = np.full(M, 1.0 / M)
                    state['parts'] = parts
                i = np.searchsorted(np.cumsum(wv), np.random.random()); ops[1] += 1; ops[2] += M
                xs_ = parts[min(i, M - 1)].copy()
                state['lw'] = lw
            elif base == 'GTS':
                if 'mu' not in state:
                    # prior moments of theta_e = t0_e (1 + a x_e) from 2000 exact prior samples
                    S = np.array([cftp(np.full(E, h), J, ptr, idx, order, ops)[0] for _ in range(2000)], float)
                    th = t0 * (1 + a * S)
                    state['mu'] = th.mean(0); state['Sig'] = np.cov(th.T) + 1e-9 * np.eye(E)
                    state['setup_ops'] = ops.copy()
                Lc = np.linalg.cholesky(state['Sig'] + 1e-9 * np.eye(E))
                ops[0] += E ** 3 // 3 + E * E; ops[1] += E
                th = state['mu'] + Lc @ np.random.normal(size=E)
                wts = np.maximum(th, 1e-6)
                mask = path(wts)
            elif base in ('CUCB', 'CombUCB1'):
                if 'n' not in state:
                    state['n'] = np.zeros(E); state['sum'] = np.zeros(E)
                nn = state['n']; sm = state['sum']
                c = 1.5 if base == 'CUCB' else 1.5
                tt = t + 1
                lcb = np.where(nn > 0, sm / np.maximum(nn, 1) - a * t0 * np.sqrt(c * np.log(tt) / np.maximum(nn, 1)), t0)
                wts = np.maximum(lcb, t0)
                ops[0] += 3 * E; ops[3] += 2 * E; ops[2] += E
                mask = path(wts)
            elif base == 'GR':
                if g['n'] == 3:
                    p = exact_logp(X, pairs, H, J)
                    m = p @ X
                else:
                    m = np.mean([cftp(H, J, ptr, idx, order, ops)[0] for _ in range(GR_SAMPLES)], axis=0)
                wts = t0 * (1 + a * m)
                mask = path(wts)
            else:
                raise ValueError(mname)
            if base not in ('GTS', 'CUCB', 'CombUCB1', 'GR'):
                wts = t0 * (1.0 + a * xs_)
                mask = path(wts)
            opt = path(mu)
            regret[t] = float(mu @ mask - mu @ opt)
            # observe traversed edges
            on = np.nonzero(mask)[0]
            y = mu[on] + noise[t, on]
            if decay != 1.0:
                Hobs *= decay
            if base in ('CUCB', 'CombUCB1'):
                state['n'][on] += 1; state['sum'][on] += y
            elif base == 'GTS':
                mu_, Sg = state['mu'], state['Sig']
                for e, ye in zip(on, y):
                    k_ = Sg[:, e] / (Sg[e, e] + s * s)
                    mu_ = mu_ + k_ * (ye - mu_[e])
                    Sg = Sg - np.outer(k_, Sg[e, :])
                    ops[0] += 2 * E * E + 2 * E
                state['mu'], state['Sig'] = mu_, Sg
            else:
                dH = obs_field(y, t0[on], a, s)
                ops[0] += 4 * len(on)
                Hobs[on] += dH
                if base.startswith('SMC'):
                    state['lw'] = state['lw'] + state['parts'][:, on] @ dH
                    ops[0] += M * len(on)
                if base.startswith('ENS'):
                    Mn = state['Hm'].shape[0]
                    ypert = y[None, :] + np.random.normal(0, s, (Mn, len(on)))
                    ops[1] += Mn * len(on)
                    for mm in range(Mn):
                        state['Hm'][mm, on] += obs_field(ypert[mm], t0[on], a, s)
                    ops[0] += 4 * Mn * len(on)
                    if decay != 1.0:
                        state['Hm'] = h + (state['Hm'] - h) * decay
        rec = dict(R=float(regret.sum()), curve=[float(v) for v in np.cumsum(regret)[9::10]],
                   ops=[int(v) for v in ops], ops_total=int(ops.sum()), sec=time.time() - t1)
        if Tco:
            rec['Tco_mean'] = float(np.mean(Tco)); rec['Tco_max'] = int(np.max(Tco))
        if 'setup_ops' in state:
            rec['setup_ops'] = int(state['setup_ops'].sum())
        out[mname] = rec
    return out


ALL_METHODS = (['OR', 'GR', 'EX', 'PCFTP', 'PWARM'] + ['G%d' % k for k in KS] + ['SW%d' % k for k in KS]
               + ['PM', 'IND', 'MF', 'SMC16', 'SMC64', 'SMC256', 'ENS8', 'ENS32', 'GTS', 'CUCB'])
# CombUCB1 (Kveton et al. 2015) uses the same bonus sqrt(1.5 ln t / n) as CUCB here, so only CUCB is run.


def main():
    n, snr, J, inst, r0, r1, outp = (int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]),
                                     int(sys.argv[5]), int(sys.argv[6]), sys.argv[7])
    cond = sys.argv[8] if len(sys.argv) > 8 else 'main'
    methods = sys.argv[9].split(',') if len(sys.argv) > 9 and sys.argv[9] != 'all' else list(ALL_METHODS)
    if n > 8:
        methods = [m for m in methods if m != 'EX']
    if cond == 'nonstat':
        methods = methods + [m + '_dk' for m in methods if m not in ('OR', 'GR', 'GTS', 'CUCB', 'CombUCB1')]
    a, s = SNR[snr]
    g, t0, h, xt = make_instance(n, J, inst, cond)
    X = enumerate_states(g['E']) if n == 3 else None
    jt = ColumnJT(g) if n in (3, 8) else None
    P = pair_list(g)
    res = dict(n=n, snr=snr, J=J, inst=inst, cond=cond, h=h, E=g['E'], ncol=g['ncol'],
               xtrue_mean=float(xt.mean()), reps={})
    for rep in range(r0, r1):
        res['reps'][rep] = run_rep(g, t0, h, J, a, s, xt, rep, methods, cond, jt=jt, X=X, P=P)
        json.dump(res, open(outp + '.tmp', 'w'))
    os.replace(outp + '.tmp', outp)


if __name__ == '__main__':
    main()
