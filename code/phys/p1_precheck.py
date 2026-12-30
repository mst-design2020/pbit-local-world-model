"""P1 pilot step 1: S1 pre-check (plan 12.3). EXPF_tw = infinite-speed chip with tau_b = tau_w,
same readout window W = tau_obs and lambda. Also EXPF with tuned tau_b (EXPF_opt grid) and
PRIOR_LAST, across observation regimes, on development landscapes 1..12."""
import sys, json, numpy as np
sys.path.insert(0, 'code/phys')
import p1world as pw
lams = (1e-2, 1e-3, 1e-4)
regs = [(o, s) for o in (1, 3, 10, 30, 100) for s in (0.1, 1/32)]
tbs = (0.01, 0.03, 0.1, 0.3, 1.0)
out = []
for opt, sig in regs:
    P = dict(pw.DEFAULTS); P['regimes'] = {'r': dict(obs_per_tauw=opt, sigma=sig)}
    for seed in range(1, 13):
        W = pw.World(seed, P); S = W.simulate(1000, 'r', np.random.default_rng(1000 + seed))
        b = 100
        f = pw.run_filters(W, S, lams)
        row = dict(obs_per_tauw=opt, sigma=sig, seed=seed, tau_w=W.tau_w)
        for l in lams:
            m = {a: f[a][l][b:].mean() for a in f}
            G = m['FLOOR'] - m['CEIL_M']
            row[f'G_{l}'] = G; row[f'CEILF_minus_M_{l}'] = m['CEIL_F'] - m['CEIL_M']
            row[f'PL_{l}'] = (m['PRIOR_LAST'] - m['CEIL_M']) / G
        for tb in tbs:
            e = pw.run_expf(W, S, tb * W.tau_w, S['tau_obs'], lams)
            for l in lams:
                G = row[f'G_{l}']; mM = f['CEIL_M'][l][b:].mean()
                row[f'EXPF_{tb}_{l}'] = (e[l][b:].mean() - mM) / G
        out.append(row)
    sel = [r for r in out if r['obs_per_tauw'] == opt and r['sigma'] == sig]
    g = lambda k: np.median([r[k] for r in sel])
    print(f"obs/tw={opt:4} sig={sig:.3f} G={g('G_0.001'):.2f} PL={g('PL_0.001'):6.2f} "
          f"EXPF_tw={g('EXPF_1.0_0.001'):6.2f} " +
          ' '.join(f"tb{tb}={g(f'EXPF_{tb}_0.001'):.2f}" for tb in tbs[:-1]), flush=True)
json.dump(out, open('results/phys/p1_precheck.json', 'w'), indent=0)
