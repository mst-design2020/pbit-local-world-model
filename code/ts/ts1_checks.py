"""Pre-run checks for TS1 (plan section 6), on development seeds only.
1. 3x3: along one TS trajectory (dev instance 1, high SNR, J=0.8), at every day, TV distance between
   N samples of P-CFTP (and of G-k, SW-k, PM) and the exact posterior, against the TV of N exact draws.
2. 8x8: P-CFTP marginals and neighbour-pair correlations vs the column transfer (exact) samples.
3. 16x16: P-CFTP vs a long Swendsen-Wang chain (marginals, pair correlations).
4. Coalescence-time distribution of P-CFTP at J=0.8 (posterior after the dev trajectory).
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ts1core import *
from ts1methods import sw_sweep, map_graphcut, pm_costs
from ts1run import make_instance, SNR, T_DAYS

out = {}
N = 20000
np.random.seed(123)
# ---- 1. 3x3 per-day TV
n, J = 3, 0.8
a, s = SNR['hi']
g, t0, h, xt = make_instance(n, J, 1, 'main')
E = g['E']; X = enumerate_states(E); P = pair_list(g); w = 1 << np.arange(E)
deg = np.diff(g['ptr']).astype(float)
V = n * n
rs = np.random.RandomState(999)
Hobs = np.zeros(E)
mu = t0 * (1 + a * xt)
rows = []
for t in range(T_DAYS):
    H = h + Hobs
    p = exact_logp(X, P, H, J)
    ops = np.zeros(5, np.int64)
    def tv(samples):
        c = np.bincount(samples @ w, minlength=2 ** E) / len(samples)
        return 0.5 * np.abs(c - p).sum()
    if t % 10 == 0:   # full set of samplers every 10th day, P-CFTP and exact every day
        S_pc = np.array([cftp(H, J, g['ptr'], g['idx'], g['order'], ops)[0] for _ in range(N)])
        S_ex = X[np.random.choice(len(p), N, p=p)]
        x = np.zeros(E, np.int8); S_g4 = []
        for _ in range(N):
            gibbs_k(x, H, J, g['ptr'], g['idx'], g['order'], 4, ops); S_g4.append(x.copy())
        x = np.zeros(E, np.int8); S_sw = []
        for _ in range(N):
            sw_sweep(x, H, J, P, deg, ops); S_sw.append(x.copy())
        S_pm = np.array([map_graphcut(pm_costs(H, J, P, np.random.logistic(size=E)), J, P, ops) for _ in range(N)])
        rows.append(dict(t=t, pcftp=tv(S_pc), exact=tv(S_ex), g4_chain=tv(np.array(S_g4)),
                         sw_chain=tv(np.array(S_sw)), pm=tv(S_pm)))
    else:
        S_pc = np.array([cftp(H, J, g['ptr'], g['idx'], g['order'], ops)[0] for _ in range(N // 4)])
        S_ex = X[np.random.choice(len(p), N // 4, p=p)]
        rows.append(dict(t=t, pcftp=tv(S_pc), exact=tv(S_ex)))
    # TS step with an exact sample (trajectory for the check)
    xs = X[np.random.choice(len(p), p=p)]
    mask = dijkstra_path(t0 * (1 + a * xs), g['aptr'], g['anode'], g['aedge'], g['src'], g['dst'], V)
    on = np.nonzero(mask)[0]
    y = mu[on] + rs.normal(0, s, len(on))
    Hobs[on] += obs_field(y, t0[on], a, s)
pc = np.array([r['pcftp'] for r in rows]); ex = np.array([r['exact'] for r in rows])
full = [r for r in rows if 'pm' in r]
out['check1_3x3'] = dict(days=T_DAYS, N_full=N, N_other=N // 4,
                         pcftp_minus_exact_mean=float((pc - ex).mean()),
                         pcftp_minus_exact_sd=float((pc - ex).std()),
                         frac_days_pcftp_above_exact=float((pc > ex).mean()),
                         every10=dict(pcftp=float(np.mean([r['pcftp'] for r in full])),
                                      exact=float(np.mean([r['exact'] for r in full])),
                                      g4_chain=float(np.mean([r['g4_chain'] for r in full])),
                                      sw_chain=float(np.mean([r['sw_chain'] for r in full])),
                                      pm=float(np.mean([r['pm'] for r in full]))))
print(json.dumps(out['check1_3x3'], indent=1), flush=True)

# ---- 2. 8x8 marginals and pair correlations vs exact column transfer
for n in (8, 16):
    for J in (0.3, 0.8):
        a, s = SNR['lo']
        g, t0, h, xt = make_instance(n, J, 2, 'main')
        E = g['E']; P = pair_list(g)
        rs = np.random.RandomState(5)
        H = np.full(E, h)
        on = rs.choice(E, E // 3, replace=False)   # a posterior with observations on a third of the edges
        H[on] += obs_field(t0[on] * (1 + a * xt[on]) + rs.normal(0, s, len(on)), t0[on], a, s)
        ops = np.zeros(5, np.int64)
        M = 4000
        res = [cftp(H, J, g['ptr'], g['idx'], g['order'], ops) for _ in range(M)]
        S1 = np.array([r[0] for r in res], float)
        Tc = np.array([r[1] for r in res])
        if n == 8:
            jt = ColumnJT(g)
            _, smp = jt.run(H, J, M, rng=np.random.default_rng(8))
            S2 = np.array(smp, float); ref = 'column transfer (exact)'
        else:
            x = np.zeros(E, np.int8); deg = np.diff(g['ptr']).astype(float); S2 = []
            for _ in range(500):
                sw_sweep(x, H, J, P, deg, ops)
            for i in range(M * 10):
                sw_sweep(x, H, J, P, deg, ops)
                if i % 10 == 0:
                    S2.append(x.copy())
            S2 = np.array(S2, float); ref = 'Swendsen-Wang chain (thinned 10)'
        m1, m2 = S1.mean(0), S2.mean(0)
        c1 = (S1[:, P[:, 0]] * S1[:, P[:, 1]]).mean(0) - m1[P[:, 0]] * m1[P[:, 1]]
        c2 = (S2[:, P[:, 0]] * S2[:, P[:, 1]]).mean(0) - m2[P[:, 0]] * m2[P[:, 1]]
        se = np.sqrt(m1 * (1 - m1) / M + m2 * (1 - m2) / M) + 1e-12
        z = (m1 - m2) / se
        key = 'check_%dx%d_J%g' % (n, n, J)
        out[key] = dict(reference=ref, samples=M, max_abs_marg_diff=float(np.abs(m1 - m2).max()),
                        frac_abs_z_gt_3=float((np.abs(z) > 3).mean()),
                        max_abs_paircov_diff=float(np.abs(c1 - c2).max()),
                        coalescence_T_mean=float(Tc.mean()), coalescence_T_p99=float(np.quantile(Tc, 0.99)),
                        coalescence_T_max=int(Tc.max()))
        print(key, json.dumps(out[key]), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'ts', 'checks.json'), 'w'), indent=1)
