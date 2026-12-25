"""Pre-run checks of PLAN_TS2.md v3 section 6 (dev seeds only). Writes results/ts/checks_ts2.json.
1. CFTP components: monotonicity of sweep2, reuse of stored randomness (reproducibility), colour order.
2. 8x8 J1.0/1.2: P-CFTP marginals and pair covariances vs exact junction-tree samples on posteriors.
3. 16x16 J1.0/1.2: P-CFTP vs long SW and long Gibbs chains from all-0 / all-1 / random starts (R-hat of the
   congestion fraction, autocorrelation time), marginals.
4. Coalescence-time distribution on posteriors (mean, q99, max).
5. Operation counts of one heat-bath sweep on 3x3 against a hand count."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ts1core import make_grid, pair_list, obs_field, ColumnJT, dijkstra_path
from ts1run import prior_h, SNR
from ts2core import sweep2, gibbs_k2, cftp2, sw_sweep2, nb_seed

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'ts', 'checks_ts2.json')
res = {}
rng = np.random.RandomState(1)
np.random.seed(1)


def posterior_fields(g, h, J, a, s, days, seed):
    """Observation field after `days` days of random monotone paths on dev world (seed)."""
    E = g['E']; ops = np.zeros(5, np.int64)
    nb_seed(seed)
    xt, _ = cftp2(np.full(E, h), J, g['ptr'], g['idx'], g['order'], ops)
    r = np.random.RandomState(seed)
    t0 = r.uniform(1, 2, E)
    Hobs = np.zeros(E)
    V = g['n'] ** 2
    for d in range(days):
        w = r.uniform(0.5, 1.5, E)
        mask = dijkstra_path(w, g['aptr'], g['anode'], g['aedge'], g['src'], g['dst'], V)
        on = np.nonzero(mask)[0]
        y = t0[on] * (1 + a * xt[on]) + r.normal(0, s, len(on))
        Hobs[on] += obs_field(y, t0[on], a, s)
    return h + Hobs


# 1. components
g = make_grid(8); E = g['E']; ops = np.zeros(5, np.int64)
H = np.full(E, prior_h(8, 1.2))
viol = 0
for trial in range(200):
    lo = (rng.random_sample(E) < 0.3).astype(np.int8); hi = np.maximum(lo, (rng.random_sample(E) < 0.5).astype(np.int8))
    for t in range(20):
        U = rng.random_sample(E)
        sweep2(lo, H, 1.2, g['ptr'], g['idx'], g['order'], U, ops); sweep2(hi, H, 1.2, g['ptr'], g['idx'], g['order'], U, ops)
        viol += int((lo > hi).any())
nb_seed(5); a1, T1 = cftp2(H, 1.2, g['ptr'], g['idx'], g['order'], ops)
nb_seed(5); a2, T2 = cftp2(H, 1.2, g['ptr'], g['idx'], g['order'], ops)
col_ok = all(len(set(g['order'][g['cptr'][c]:g['cptr'][c + 1]]) & set(np.concatenate([g['idx'][g['ptr'][e]:g['ptr'][e + 1]] for e in g['order'][g['cptr'][c]:g['cptr'][c + 1]]]))) == 0
             for c in range(len(g['cptr']) - 1))
res['components'] = dict(monotonicity_violations=viol, reproducible=bool((a1 == a2).all() and T1 == T2), colour_classes_independent=bool(col_ok))
print(res['components'], flush=True)

# 5. hand count (3x3, one sweep): MACs = sum deg, rand = E, cmp = E, exp = E, mem = sum deg + E
g3 = make_grid(3); E3 = g3['E']; o = np.zeros(5, np.int64)
x = np.zeros(E3, np.int8); gibbs_k2(x, np.zeros(E3), 1.0, g3['ptr'], g3['idx'], g3['order'], 1, o)
sd = int(np.diff(g3['ptr']).sum())
res['hand_count_3x3'] = dict(counted=[int(v) for v in o], expected=[sd, E3, E3, E3, sd + E3], ok=bool(list(o) == [sd, E3, E3, E3, sd + E3]))
print(res['hand_count_3x3'], flush=True)

a, s = SNR['mid']
# 2. 8x8 vs JT
for J in (1.0, 1.2):
    h = prior_h(8, J); jt = ColumnJT(g); P = pair_list(g)
    for days in (0, 50, 300):
        Hp = posterior_fields(g, h, J, a, s, days, seed=1 + days)
        N = 4000
        o = np.zeros(5, np.int64)
        C = np.array([cftp2(Hp, J, g['ptr'], g['idx'], g['order'], o)[0] for _ in range(N)], float)
        Tc_ = []
        _, S = jt.run(Hp, J, N, rng=np.random)
        S = np.array(S, float)
        m1, m2 = C.mean(0), S.mean(0)
        se = np.sqrt(m1 * (1 - m1) / N + m2 * (1 - m2) / N) + 1e-12
        z = (m1 - m2) / se
        c1 = (C[:, P[:, 0]] * C[:, P[:, 1]]).mean(0) - m1[P[:, 0]] * m1[P[:, 1]]
        c2 = (S[:, P[:, 0]] * S[:, P[:, 1]]).mean(0) - m2[P[:, 0]] * m2[P[:, 1]]
        res['8x8_J%g_day%d' % (J, days)] = dict(max_abs_marg=float(np.abs(m1 - m2).max()), frac_z_gt3=float((np.abs(z) > 3).mean()),
                                                max_abs_paircov=float(np.abs(c1 - c2).max()),
                                                frac_mean_cftp=float(C.mean()), frac_mean_jt=float(S.mean()))
        print('8x8', J, days, res['8x8_J%g_day%d' % (J, days)], flush=True)

# 3./4. 16x16
g16 = make_grid(16); E16 = g16['E']; P16 = pair_list(g16); deg16 = np.diff(g16['ptr']).astype(float)
for J in (1.0, 1.2):
    h = prior_h(16, J)
    for days in (0, 300):
        Hp = posterior_fields(g16, h, J, a, s, days, seed=2 + days)
        o = np.zeros(5, np.int64); Tc = []
        C = []
        t = time.time()
        for _ in range(600):
            x_, T_ = cftp2(Hp, J, g16['ptr'], g16['idx'], g16['order'], o); C.append(x_); Tc.append(T_)
        C = np.array(C, float)
        chains = {}
        L = 20000
        for kind in ('SW', 'G'):
            fr = []
            ms = []
            for init in ('zero', 'one', 'rand'):
                x = np.zeros(E16, np.int8) if init == 'zero' else (np.ones(E16, np.int8) if init == 'one' else (rng.random_sample(E16) < 0.3).astype(np.int8))
                f, acc = [], np.zeros(E16)
                for it in range(L):
                    if kind == 'SW':
                        sw_sweep2(x, Hp, J, P16, deg16, o)
                    else:
                        gibbs_k2(x, Hp, J, g16['ptr'], g16['idx'], g16['order'], 1, o)
                    if it >= L // 5:
                        f.append(x.mean()); acc += x
                fr.append(np.array(f)); ms.append(acc / (L - L // 5))
            Fm = np.array([v.mean() for v in fr]); W = np.mean([v.var(ddof=1) for v in fr]); n_ = len(fr[0])
            Bv = n_ * Fm.var(ddof=1); rhat = float(np.sqrt(((n_ - 1) / n_ * W + Bv / n_) / W)) if W > 0 else float('nan')
            f0 = fr[2] - fr[2].mean(); ac = np.correlate(f0, f0, 'full')[len(f0) - 1:] / (f0.var() * len(f0) + 1e-12)
            cut = np.argmax(ac < 0.05) if (ac < 0.05).any() else len(ac)
            tau = float(1 + 2 * ac[1:max(cut, 1)].sum())
            mm = np.mean(ms, 0)
            chains[kind] = dict(rhat_fraction=rhat, tau_fraction_sweeps=tau, max_abs_marg_vs_cftp=float(np.abs(mm - C.mean(0)).max()),
                                frac_mean=float(np.mean(Fm)), frac_by_init=[float(v) for v in Fm])
        res['16x16_J%g_day%d' % (J, days)] = dict(Tco_mean=float(np.mean(Tc)), Tco_q99=float(np.quantile(Tc, 0.99)), Tco_max=int(max(Tc)),
                                                  frac_mean_cftp=float(C.mean()), chains=chains, sec=time.time() - t)
        print('16x16', J, days, res['16x16_J%g_day%d' % (J, days)], flush=True)
        json.dump(res, open(OUT, 'w'), indent=1)
json.dump(res, open(OUT, 'w'), indent=1)
