"""TS2 runner (PLAN_TS2.md v3): one instance x repeats x methods, common random numbers.

usage: python ts2run.py n snr J inst rep_from rep_to out.json [methods=all]
T is 1000 days (env TS_T_DAYS overrides for development only).
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ts1core import make_grid, dijkstra_path, pair_list, obs_field, ColumnJT
from ts1methods import map_graphcut, pm_costs
from ts2core import gibbs_k2, cftp2, sand, sw_sweep2, mean_field2, nb_seed, gibbs_event
from ts1run import SNR, prior_h

T_DAYS = int(os.environ.get('TS_T_DAYS', '1000'))
# TS_NOISE_PER_INSTANCE=1: seed the observation-noise matrix by (repetition, instance) instead of repetition only
# (sensitivity analysis added after the report review; the original runs used the repetition index only).
NOISE_PER_INST = os.environ.get('TS_NOISE_PER_INSTANCE', '0') == '1'
CUR_INST = [None]
KS = [1, 2, 4, 8, 16, 32, 64]
GR_SAMPLES = 32
N_PRIOR = 2000          # prior samples for GTS moments and the HIND mixing distribution (as in TS1 GTS)
P_INIT = 0.3            # warm chains start from independent Bernoulli(prior marginal), plan section 5


def make_instance(n, J, inst):
    g = make_grid(n)
    E = g['E']
    rs = np.random.RandomState(10_000 + inst)
    t0 = rs.uniform(1.0, 2.0, E)
    h = prior_h(n, J)
    np.random.seed(20_000 + inst); nb_seed(20_000 + inst)
    ops = np.zeros(5, np.int64)
    xt, _ = cftp2(np.full(E, h), J, g['ptr'], g['idx'], g['order'], ops)
    return g, t0, h, xt


def prior_samples(g, h, J, inst):
    """N_PRIOR exact prior samples (shared by GTS and HIND within an instance); returns samples and ops."""
    E = g['E']
    np.random.seed(60_000 + inst); nb_seed(60_000 + inst)
    ops = np.zeros(5, np.int64)
    S = np.array([cftp2(np.full(E, h), J, g['ptr'], g['idx'], g['order'], ops)[0] for _ in range(N_PRIOR)], np.int8)
    return S, ops


def run_rep(g, t0, h, J, a, s, xt, rep, methods, jt, S_prior, S_ops):
    E, V, n = g['E'], g['n'] ** 2, g['n']
    ptr, idx, order = g['ptr'], g['idx'], g['order']
    pairs = pair_list(g)
    deg = np.diff(ptr).astype(np.float64)
    noise = np.random.RandomState([30_000 + rep, CUR_INST[0]] if NOISE_PER_INST else 30_000 + rep).normal(0, s, (T_DAYS, E))
    aptr, anode, aedge, src, dst = g['aptr'], g['anode'], g['aedge'], g['src'], g['dst']
    mu = t0 * (1.0 + a * xt)

    def path(w):
        return dijkstra_path(w, aptr, anode, aedge, src, dst, V)
    opt = path(mu)
    out = {}
    for mname in methods:
        seed_m = 50_000 + rep * 97 + sum(ord(ch) * (i + 1) for i, ch in enumerate(mname)) % 9973
        np.random.seed(seed_m); nb_seed(seed_m)
        ops = np.zeros(5, np.int64)
        Hobs = np.zeros(E)
        regret = np.zeros(T_DAYS)
        daily = np.zeros(T_DAYS, np.int64)
        Tco = []
        state = {}
        x = None
        prev_mask = None
        switches = 0
        t1 = time.time()
        if mname in ('GTS', 'HIND'):
            ops += S_ops            # cost of the prior samples is charged to the methods that use them
        for t in range(T_DAYS):
            o_before = int(ops.sum())
            H = h + Hobs
            wts = None
            if mname == 'OR':
                xs_ = xt
            elif mname.startswith('EX'):
                beta = float(mname[3:]) if mname.startswith('EXb') else 1.0
                _, smp = jt.run(beta * H, beta * J, 1, rng=np.random)
                xs_ = smp[0]
                ops[0] += jt.ops_per_round; ops[3] += jt.ops_per_round // 6
            elif mname == 'PCFTP':
                xs_, Tc = cftp2(H, J, ptr, idx, order, ops)
                Tco.append(int(Tc))
            elif mname == 'PSAND':
                if x is None:
                    x = (np.random.random(E) < P_INIT).astype(np.int8); ops[1] += E; ops[2] += E; ops[4] += E
                Tco.append(int(sand(x, H, J, ptr, idx, order, ops)))
                xs_ = x.copy()
            elif mname[0] == 'G' and mname[1:].isdigit():
                if x is None:
                    x = (np.random.random(E) < P_INIT).astype(np.int8); ops[1] += E; ops[2] += E; ops[4] += E
                gibbs_k2(x, H, J, ptr, idx, order, int(mname[1:]), ops)
                xs_ = x.copy()
            elif mname[0] == 'C' and mname[1:].isdigit():
                # cold restart ablation (TS4 descriptive): fresh Bernoulli(prior marginal) state every day, k sweeps
                x = (np.random.random(E) < P_INIT).astype(np.int8); ops[1] += E; ops[2] += E; ops[4] += E
                gibbs_k2(x, H, J, ptr, idx, order, int(mname[1:]), ops)
                xs_ = x.copy()
            elif mname == 'GQ':
                if x is None:
                    x = (np.random.random(E) < P_INIT).astype(np.int8); ops[1] += E; ops[2] += E; ops[4] += E
                    seeds = np.arange(E, dtype=np.int64)
                else:
                    seeds = state['last_on']
                state.setdefault('nupd', []).append(int(gibbs_event(x, H, J, ptr, idx, seeds, ops)))
                xs_ = x.copy()
            elif mname.startswith('SW') and mname[2:].isdigit():
                if x is None:
                    x = (np.random.random(E) < P_INIT).astype(np.int8); ops[1] += E; ops[2] += E; ops[4] += E
                for _ in range(int(mname[2:])):
                    sw_sweep2(x, H, J, pairs, deg, ops)
                xs_ = x.copy()
            elif mname == 'PM':
                gam = np.random.logistic(size=E); ops[1] += 2 * E; ops[3] += 2 * E
                xs_ = map_graphcut(pm_costs(H, J, pairs, gam), J, pairs, ops)
            elif mname.startswith('ENS'):
                M = int(mname[3:])
                if 'Hm' not in state:
                    state['Hm'] = h + np.random.logistic(size=(M, E)); ops[1] += 2 * M * E; ops[3] += 2 * M * E
                m = np.random.randint(M); ops[1] += 1
                xs_ = map_graphcut(pm_costs(state['Hm'][m].copy(), J, pairs, np.zeros(E)), J, pairs, ops)
            elif mname == 'IND':
                pe = 1.0 / (1.0 + np.exp(-np.clip(H, -50, 50)))
                xs_ = (np.random.random(E) < pe).astype(np.int8)
                ops[3] += E; ops[1] += E; ops[2] += E; ops[4] += 2 * E
            elif mname == 'HIND':
                # edges independent given a common rate theta; theta's prior = empirical distribution of the
                # congestion fraction in exact prior samples (support k/E). Exact posterior over that support.
                if 'th' not in state:
                    k = S_prior.sum(1)
                    cnt = np.bincount(k, minlength=E + 1).astype(float)
                    sup = np.nonzero(cnt)[0]
                    state['th'] = sup / E
                    state['lp'] = np.log(cnt[sup] / cnt.sum())
                th, lp = state['th'], state['lp']
                obs = np.nonzero(Hobs)[0]
                with np.errstate(divide='ignore'):
                    l1 = np.log(th)[:, None] + Hobs[obs][None, :]
                    l0 = np.log1p(-th)[:, None] + np.zeros(len(obs))[None, :]
                lpost = lp + np.logaddexp(l1, l0).sum(1)
                ops[0] += len(th) * len(obs) * 2; ops[3] += 2 * len(th) * len(obs)
                w = np.exp(lpost - lpost.max()); w /= w.sum(); ops[3] += len(th)
                thv = th[min(np.searchsorted(np.cumsum(w), np.random.random()), len(th) - 1)]; ops[1] += 1; ops[2] += len(th)
                with np.errstate(divide='ignore'):
                    z = np.log(thv) - np.log1p(-thv) + Hobs
                pe = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
                xs_ = (np.random.random(E) < pe).astype(np.int8)
                ops[3] += E; ops[1] += E; ops[2] += E; ops[4] += 2 * E
            elif mname == 'MF':
                if 'q' not in state:
                    state['q'] = np.full(E, 0.5)
                mean_field2(state['q'], H, J, ptr, idx, order, ops)
                xs_ = (np.random.random(E) < state['q']).astype(np.int8); ops[1] += E; ops[2] += E
            elif mname == 'MFG':
                # greedy baseline (TS4 descriptive): mean-field marginals, no posterior sampling
                if 'q' not in state:
                    state['q'] = np.full(E, 0.5)
                mean_field2(state['q'], H, J, ptr, idx, order, ops)
                wts = t0 * (1.0 + a * state['q']); ops[0] += 2 * E
            elif mname.startswith('SMC'):
                M, kmv = (int(v) for v in mname[3:].split('k'))
                if 'parts' not in state:
                    parts = np.zeros((M, E), np.int8)
                    for i in range(M):
                        parts[i], _ = cftp2(np.full(E, h), J, ptr, idx, order, ops)
                    state['parts'] = parts; state['lw'] = np.zeros(M); state['ess'] = []
                lw = state['lw']; parts = state['parts']
                wv = np.exp(lw - lw.max()); wv /= wv.sum(); ops[3] += M; ops[0] += 2 * M
                ess = 1.0 / (wv ** 2).sum(); state['ess'].append(float(ess))
                if ess < M / 2.0:
                    u0 = np.random.random() / M; ops[1] += 1
                    ii = np.minimum(np.searchsorted(np.cumsum(wv), u0 + np.arange(M) / M), M - 1)
                    parts = parts[ii].copy(); ops[2] += 2 * M; ops[4] += 2 * M * E
                    for i in range(M):
                        gibbs_k2(parts[i], H, J, ptr, idx, order, kmv, ops)
                    lw = np.zeros(M); wv = np.full(M, 1.0 / M); state['parts'] = parts
                i = np.searchsorted(np.cumsum(wv), np.random.random()); ops[1] += 1; ops[2] += M
                xs_ = parts[min(i, M - 1)].copy()
                state['lw'] = lw
            elif mname == 'GTS':
                if 'mu' not in state:
                    th_ = t0 * (1 + a * S_prior.astype(float))
                    state['mu'] = th_.mean(0); state['Sig'] = np.cov(th_.T) + 1e-9 * np.eye(E)
                Lc = np.linalg.cholesky(state['Sig'] + 1e-9 * np.eye(E))
                ops[0] += E ** 3 // 3 + E * E; ops[1] += E
                wts = np.maximum(state['mu'] + Lc @ np.random.normal(size=E), 1e-6)
            elif mname == 'CUCB':
                if 'n' not in state:
                    state['n'] = np.zeros(E); state['sum'] = np.zeros(E)
                nn, sm = state['n'], state['sum']
                lcb = np.where(nn > 0, sm / np.maximum(nn, 1) - a * t0 * np.sqrt(1.5 * np.log(t + 1) / np.maximum(nn, 1)), t0)
                wts = np.maximum(lcb, t0); ops[0] += 3 * E; ops[3] += 2 * E; ops[2] += E
            elif mname == 'GR':
                m = np.mean([cftp2(H, J, ptr, idx, order, ops)[0] for _ in range(GR_SAMPLES)], axis=0)
                wts = t0 * (1 + a * m)
            else:
                raise ValueError(mname)
            if wts is None:
                wts = t0 * (1.0 + a * xs_)
            mask = path(wts)
            if prev_mask is not None and not np.array_equal(mask, prev_mask):
                switches += 1
            prev_mask = mask
            regret[t] = float(mu @ mask - mu @ opt)
            on = np.nonzero(mask)[0]
            state['last_on'] = on.astype(np.int64)
            y = mu[on] + noise[t, on]
            if mname == 'CUCB':
                state['n'][on] += 1; state['sum'][on] += y
            elif mname == 'GTS':
                mu_, Sg = state['mu'], state['Sig']
                for e, ye in zip(on, y):
                    k_ = Sg[:, e] / (Sg[e, e] + s * s)
                    mu_ = mu_ + k_ * (ye - mu_[e]); Sg = Sg - np.outer(k_, Sg[e, :])
                    ops[0] += 2 * E * E + 2 * E
                state['mu'], state['Sig'] = mu_, Sg
            else:
                dH = obs_field(y, t0[on], a, s)
                ops[0] += 4 * len(on)
                Hobs[on] += dH
                if mname.startswith('SMC'):
                    state['lw'] = state['lw'] + state['parts'][:, on] @ dH
                    ops[0] += state['parts'].shape[0] * len(on)
                if mname.startswith('ENS'):
                    Mn = state['Hm'].shape[0]
                    ypert = y[None, :] + np.random.normal(0, s, (Mn, len(on))); ops[1] += Mn * len(on)
                    for mm in range(Mn):
                        state['Hm'][mm, on] += obs_field(ypert[mm], t0[on], a, s)
                    ops[0] += 4 * Mn * len(on)
            daily[t] = int(ops.sum()) - o_before
        rec = dict(R=float(regret.sum()), curve=[float(v) for v in np.cumsum(regret)[9::10]],
                   ops=[int(v) for v in ops], ops_total=int(ops.sum()),
                   ops_day_q=[int(np.quantile(daily, q)) for q in (0.5, 0.9, 0.99)],
                   switches=switches, sec=time.time() - t1)
        if mname in ('GTS', 'HIND'):
            rec['setup_ops'] = int(S_ops.sum())
        if Tco:
            rec['Tco_mean'] = float(np.mean(Tco)); rec['Tco_q99'] = float(np.quantile(Tco, 0.99))
            rec['Tco_max'] = int(np.max(Tco))
        if 'nupd' in state:
            rec['upd_day_q'] = [float(np.quantile(state['nupd'], q)) for q in (0.5, 0.9, 0.99)]
        if 'ess' in state:
            rec['ess_mean'] = float(np.mean(state['ess']))
        out[mname] = rec
    return out


SMC_V = ['SMC%dk%d' % (M, k) for M in (16, 64, 256) for k in (1, 4, 16)]
ALL_METHODS = (['OR', 'GR', 'EX', 'EXb0.6', 'EXb1.5', 'PCFTP', 'PSAND'] + ['G%d' % k for k in KS]
               + ['SW%d' % k for k in KS] + ['GQ', 'PM', 'IND', 'HIND', 'MF'] + SMC_V + ['ENS8', 'ENS32', 'GTS', 'CUCB'])


def main():
    n, snr, J, inst, r0, r1, outp = (int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]),
                                     int(sys.argv[5]), int(sys.argv[6]), sys.argv[7])
    methods = sys.argv[8].split(',') if len(sys.argv) > 8 and sys.argv[8] != 'all' else list(ALL_METHODS)
    if n > 8:   # no exact junction tree at 16x16; GR would need 32 CFTP samples per day (left out, plan note)
        methods = [m for m in methods if not m.startswith('EX') and m != 'GR']
    a, s = SNR[snr]
    CUR_INST[0] = inst
    g, t0, h, xt = make_instance(n, J, inst)
    jt = ColumnJT(g) if n <= 8 else None
    S_prior, S_ops = prior_samples(g, h, J, inst) if any(m in ('GTS', 'HIND') for m in methods) else (None, np.zeros(5, np.int64))
    res = dict(n=n, snr=snr, J=J, inst=inst, h=h, E=g['E'], T=T_DAYS, xtrue_mean=float(xt.mean()), reps={})
    for rep in range(r0, r1):
        res['reps'][rep] = run_rep(g, t0, h, J, a, s, xt, rep, methods, jt, S_prior, S_ops)
        json.dump(res, open(outp + '.tmp', 'w'))
    os.replace(outp + '.tmp', outp)


if __name__ == '__main__':
    main()
