"""DW1 checks before stage 1 (results -> results/dw/checks_dw1.json).
C1 uniformisation predict vs Monte Carlo simulation of the world events (one day).
C2 rho=0: WG field prediction is the identity and pi(h+D) equals the exact static posterior (tvpi ~ 0).
C3 J=0: independent-refresh prediction and the factored filter are exact (tvpi ~ 0, FF tv ~ 0).
C4 FF integration: RK4 with 8 vs 16 steps per day.
C5 sweep_law against simulated chains (k sweeps from a product start).
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dw1core import (make_grid, prior_h_exact, StateSpace, glauber_random, gibbs_k2, nb_seed,
                     FactoredFilter, predict_field_refresh)
import dw1run

res = {}
g = make_grid(3); E = g['E']
J = 1.2; h = prior_h_exact(g, J); SS = StateSpace(g, h, J)
nb_seed(11); rng = np.random.RandomState(11)

# C1
rho = 0.1
x0 = SS.X[rng.choice(SS.S, p=SS.prior)].copy()
p0 = np.zeros(SS.S); code0 = int((x0.astype(np.int64) << np.arange(E)).sum()); p0[code0] = 1
pe = SS.predict(p0, rho)
M = 400000
xs = np.repeat(x0[None], M, 0)
ops = np.zeros(5, np.int64)
for r in range(M):
    glauber_random(xs[r], rho * E, h, J, g['ptr'], g['idx'], ops)
pm = SS.law_of_samples(xs)
res['C1_tv_predict_vs_mc'] = 0.5 * float(np.abs(pe - pm).sum())
res['C1_tv_mc_noise_floor_est'] = float(np.sqrt(SS.S / M) / 2)
# stationarity of the prior under K
res['C1_prior_invariant_tv'] = 0.5 * float(np.abs(SS.predict(SS.prior, 0.3) - SS.prior).sum())

# C2 / C3 via short runs
r0 = dw1run.run(1.2, 'mid', 0.0, 1, 1, ['EX', 'WG16', 'WG128', 'FF'], 300)
res['C2_rho0_WG128_tvpi'] = r0['methods']['WG128']['tvpi']
res['C2_rho0_WG16_tvpi'] = r0['methods']['WG16']['tvpi']
r1 = dw1run.run(0.0, 'mid', 0.1, 1, 1, ['EX', 'WG128', 'FF', 'WGg128'], 300)
res['C3_J0_WG128_tvpi'] = r1['methods']['WG128']['tvpi']
res['C3_J0_FF_tv'] = r1['methods']['FF']['tv']
res['C3_J0_WGg128_tvpi_(expected_nonzero)'] = r1['methods']['WGg128']['tvpi']

# C4
f8 = FactoredFilter(g, h, J, SS.q * 0 + 0.9, nsteps=8); f16 = FactoredFilter(g, h, J, SS.q * 0 + 0.9, nsteps=16)
f8.predict(0.3); f16.predict(0.3)
res['C4_ff_rk4_8_vs_16_maxdiff'] = float(np.abs(f8.p - f16.p).max())

# C5
Hf = h + rng.normal(0, 1, E)
nu = SS.sweep_law(SS.law_of_product(SS.q), Hf, 2)
M = 200000
xs = (rng.random_sample((M, E)) < SS.q).astype(np.int8)
for r in range(M):
    gibbs_k2(xs[r], Hf, J, g['ptr'], g['idx'], g['order'], 2, ops)
res['C5_tv_sweeplaw_vs_mc'] = 0.5 * float(np.abs(nu - SS.law_of_samples(xs)).sum())
res['C5_tv_mc_noise_floor_est'] = float(np.sqrt(SS.S / M) / 2)

os.makedirs(os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'dw'), exist_ok=True)
json.dump(res, open(os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'dw', 'checks_dw1.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
