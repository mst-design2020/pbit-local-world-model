"""Summarise results/phys/p1c_eval.json (plan v1.3 §4-5, §9-10). Medians over landscapes 37-60."""
import json, numpy as np
R = json.load(open('results/phys/p1c_eval.json')); FR = json.load(open('results/phys/p1c_frozen.json'))
key = f"{FR['readout']}_{FR['lam']}"; INFK = f"R2_{FR['lam']}"; EPS = 0.1
LG = (0.1, 0.3, 1, 3); NG = (1, 2, 4, 8, 16, 32, 64, 128)
def med(k, reg='primary', **c):
    s = [r[k] for r in R if r.get('reg') == reg and k in r and all(r.get(a) == b for a, b in c.items())]
    return float(np.median(s)) if s else float('nan')
out = {'frozen': FR}
for reg in ('primary', 'secondary'):
    print(f'== {reg}: Delta/G medians (frozen readout {key}; N=inf uses {INFK} and population R1_0.001)')
    for v in ('C1', 'C2'):
        for L in LG:
            row = [med(key, reg, var=v, N=N, kappa=1.0, beta=1.0, L=L, s=None) for N in NG]
            i_ = med(INFK, reg, var=v, N='inf', kappa=1.0, beta=1.0, L=L, s=None)
            p_ = med('R1_0.001', reg, var=v, N='inf', kappa=1.0, beta=1.0, L=L, s=None)
            r3 = med('R3_0.001', reg, var=v, N=64, kappa=1.0, beta=1.0, L=L, s=None)
            print(f'{v} L={L:4}: ' + ' '.join(f'{x:6.3f}' for x in row) + f' | inf {i_:.3f} (pop {p_:.3f}) | R3@64 {r3:.3f}')
            out[f'{reg}_{v}_L{L}'] = dict(N=dict(zip(map(str, NG), row)), inf=i_, inf_pop=p_, R3_64=r3)
    for v in ('A1', 'A2'):
        row = [med('R3_0.001', reg, var=v, N=N) for N in NG]; i_ = med('R1_0.001', reg, var=v, N='inf')
        print(f'{v} R3   : ' + ' '.join(f'{x:6.3f}' for x in row) + f' | inf {i_:.3f}')
        out[f'{reg}_{v}'] = dict(N=dict(zip(map(str, NG), row)), inf=i_)
P = 'primary'
A1inf = out[f'{P}_A1']['inf']
Lstar = next((L for L in LG if out[f'{P}_C2_L{L}']['N']['64'] <= EPS), None)
fires = Lstar is None
label = None
if fires:
    # one readout for all N->inf tests: the population (instantaneous) distribution (fixed after review)
    c1 = out[f'{P}_C1_L3']['inf_pop']; c2best = min(out[f'{P}_C2_L{L}']['inf_pop'] for L in LG)
    r3best = min(out[f'{P}_C2_L{L}']['R3_64'] for L in LG)
    label = ('bias (missing weights)' if A1inf > EPS else 'bias (finite pulse)' if c1 > EPS else
             'bias (local coupling)' if c2best > EPS else 'readout' if r3best <= EPS else 'ensemble size')
Nstar = {L: next((N for N in NG if out[f'{P}_C2_L{L}']['N'][str(N)] <= EPS), None) for L in LG}
print(f'T1c fires: {fires}; L* = {Lstar}; label = {label}; N*(L) for C2 = {Nstar}')
print('error decomposition (population readout, N->inf): A1 (missing weights) %.3f' % A1inf)
for L in LG:
    c1 = out[f'{P}_C1_L{L}']['inf_pop']; c2 = out[f'{P}_C2_L{L}']['inf_pop']
    print(f'  L={L}: C1-A1 (finite pulse) {c1 - A1inf:.3f}; C2-C1 (local coupling) {c2 - c1:.3f}')
out['T1c'] = dict(fires=fires, Lstar=Lstar, label=label, Nstar=Nstar, A1inf=A1inf)
print('== kappa at L=1 (C1 N64 / inf | C2 N64 / inf)')
for k in (1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8, 16):
    a = [med(key if N == 64 else INFK, P, var=v, N=N, kappa=k, beta=1.0, L=1, s=None) for v in ('C1', 'C2') for N in (64, 'inf')]
    print(f'k={k:7.4f} ' + ' '.join(f'{x:6.3f}' for x in a)); out[f'kappa_{k}'] = a
print('== beta at L=1, kappa 1 (C1 N64 / inf | C2 N64 / inf)')
for b in (0.5, 0.75, 1, 1.25, 1.5):
    a = [med(key if N == 64 else INFK, P, var=v, N=N, kappa=1.0, beta=b, L=1, s=None) for v in ('C1', 'C2') for N in (64, 'inf')]
    print(f'b={b:5} ' + ' '.join(f'{x:6.3f}' for x in a)); out[f'beta_{b}'] = a
print('== pulse rate s (pulse uses world time) for C2: N64 / inf, and cut fraction')
st = [r for r in R if r.get('var') == 'stats' and r['reg'] == P]
for L in LG:
    for s in (1, 3, 10, 30):
        a = med(key, P, var='C2', N=64, kappa=1.0, beta=1.0, L=L, s=s); b = med(INFK, P, var='C2', N='inf', kappa=1.0, beta=1.0, L=L, s=s)
        cut = float(np.median([r['cut'][str(s)][str(L)] for r in st]))
        print(f'L={L:4} s={s:3}: {a:6.3f} / {b:6.3f}  cut {cut:.2f}'); out[f's_C2_L{L}_s{s}'] = dict(N64=a, inf=b, cut=cut)
q = np.median([r['tau_over_tauobs_q'] for r in st], axis=0)
print('gap/tau_obs quantiles 5/25/50/75/95%:', np.round(q, 3))
json.dump(out, open('results/phys/p1c_summary.json', 'w'), indent=1)
