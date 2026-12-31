"""P4b post-hoc map (NOT registered; written after the verdict, reported as descriptive only).

Question: under the frozen P4b energy model, counts and comparators, which device correlation time tau_c and which
cell static power would make R_E = 1?  Uses the frozen p4b_energy.py functions unchanged and the same 10,000 draws.
Grid: tau_c fixed to a value on a log grid (1e-10 .. 1e-5 s) for every draw; every cell static power (sampler and
clock bias current, both comparators, input circuit, hold leakage, gating-circuit leakage) multiplied by a factor k on
a log grid (1e-3 .. 1).  All other numbers (write energies, events, gather, digital step, chip static power,
comparators, and the pin current, which is a write current) stay at their drawn values.  Output: median R_E and the fraction of draws with R_E < 1 per grid point.
-> results/phys/p4b_map_posthoc.json, figures/phys/p4b_map_posthoc.png
"""
import sys, json, os
import numpy as np
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(__file__))
import p4b_energy as P

d = P.draws(); c = P.agg_h('h')
D = P.energy_D(d); Ee, _ = P.energy_E(d)
cand = dict(Ee); cand.update(D if P.D1_OK else {})
best = np.minimum.reduce(list(cand.values()))
EH0, _, _ = P.energy_H(d, c)
assert abs(np.median(EH0 / best) - 22.068341421440568) < 1e-9, 'draws differ from the registered energy run'

TAU = np.logspace(-10, -5, 21); K = np.logspace(-3, 0, 13)
med = np.zeros((len(K), len(TAU))); frac = np.zeros_like(med)
for i, k in enumerate(K):
    dk = dict(d)
    for key in ('Pcomp', 'Pin', 'Phold', 'Pgc'):
        dk[key] = d[key] * k
    dk['s_pin'] = d['s_pin'] / k   # pin (write) current = s_pin * I * ln g stays at its drawn value
    for j, t in enumerate(TAU):
        e, _, _ = P.energy_H(dk, c, I=d['I'] * k, tau_c=np.full(P.ND, t))
        r = e / best; med[i, j] = np.median(r); frac[i, j] = np.mean(r < 1)

# tau_c alone (k = 1): smallest tau_c on the grid where median R_E < 1
row = med[-1]
res = dict(note='post-hoc, descriptive, not part of the registered analysis (osf.io/3ymfd)',
           tau_c_s=TAU.tolist(), power_factor=K.tolist(), median_R_E=med.tolist(), frac_draws_R_E_below_1=frac.tolist(),
           check_primary_median=float(np.median(EH0 / best)),
           tau_c_where_median_below_1_at_k1=[float(t) for t, m in zip(TAU, row) if m < 1],
           drawn_tau_c_range=[float(P.TH['attempt_time']['low']), float(P.TH['attempt_time']['high'])])
os.makedirs('figures/phys', exist_ok=True)
json.dump(res, open('results/phys/p4b_map_posthoc.json', 'w'), indent=1)

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
lv = [0.01, 0.1, 1, 10, 100, 1000]
cs = ax.contourf(TAU, K, med, levels=np.logspace(-2, 4, 13), norm=matplotlib.colors.LogNorm(), cmap='RdBu_r')
cl = ax.contour(TAU, K, med, levels=lv, colors='k', linewidths=[0.6, 0.6, 1.8, 0.6, 0.6, 0.6])
ax.clabel(cl, fmt=lambda v: f'{v:g}', fontsize=8)
ax.axvspan(*res['drawn_tau_c_range'], color='0.5', alpha=0.15, lw=0)
ax.plot([np.median(d['tau_c'])], [1], 'k*', ms=10)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('sMTJ correlation time tau_c (s)'); ax.set_ylabel('cell static power, factor of drawn value')
ax.set_title('P4b, median R_E (post-hoc map); thick line R_E = 1', fontsize=9)
fig.colorbar(cs, label='median R_E (H / cheapest digital)')
fig.tight_layout(); fig.savefig('figures/phys/p4b_map_posthoc.png')
print(json.dumps({k: v for k, v in res.items() if k in ('check_primary_median', 'tau_c_where_median_below_1_at_k1', 'drawn_tau_c_range')}))
for i in range(0, len(K), 3):
    print(f'k={K[i]:.3g}', ' '.join(f'{m:.3g}' for m in med[i, ::2]))
print('tau:', ' '.join(f'{t:.1e}' for t in TAU[::2]))
