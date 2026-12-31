"""Summarise results/phys/p1b_eval.json (plan v2.1 §8-9). Medians over landscapes 13-36."""
import json, numpy as np
R = json.load(open('results/phys/p1b_eval.json')); FR = json.load(open('results/phys/p1b_frozen.json'))
key = f"{FR['readout']}_{FR['lam']}"; EPS = 0.1
def med(var, reg='primary', k='R1_0.001', **c):
    s = [r[k] for r in R if r['var'] == var and r['reg'] == reg and all(r.get(a) == b for a, b in c.items())]
    return float(np.median(s)) if s else float('nan'), len(s)
out = {'frozen': FR}
for reg in ('primary', 'secondary'):
    print(f'== {reg} (median Delta/G; frozen readout {key}; R3 ideal; A1/A2 R1 and R3 at lam 1e-3)')
    for N in (1, 2, 4, 8, 16, 32, 64, 128, 'inf'):
        a = med('A1p', reg, key if N != 'inf' else f"R2_{FR['lam']}", N=N, kappa=1.0, beta=1.0, kpulse=None)[0]
        a3 = med('A1p', reg, 'R3_0.001' if N != 'inf' else 'R1_0.001', N=N, kappa=1.0, beta=1.0, kpulse=None)[0]
        b1 = med('A1', reg, 'R3_0.001', N=N, kappa=1.0, beta=1.0)[0]; b2 = med('A2', reg, 'R3_0.001', N=N, kappa=1.0, beta=1.0)[0]
        c2 = med('A2', reg, 'R1_0.001', N=N, kappa=1.0, beta=1.0)[0]
        print(f'N={N!s:>4}  A1p frozen {a:6.3f}  A1p R3 {a3:6.3f} | A1 R3 {b1:6.3f} | A2 R3 {b2:6.3f} A2 R1 {c2:6.3f}')
        out[f'{reg}_N{N}'] = dict(A1p=a, A1p_R3=a3, A1_R3=b1, A2_R3=b2, A2_R1=c2)
inf = med('A1p', 'primary', f"R2_{FR['lam']}", N='inf', kappa=1.0, beta=1.0, kpulse=None)[0]
n64 = out['primary_N64']['A1p']; r364 = out['primary_N64']['A1p_R3']
Nstar = next((N for N in (1, 2, 4, 8, 16, 32, 64, 128) if out[f'primary_N{N}']['A1p'] <= EPS), None)
t1 = Nstar is None or Nstar > 64
label = None
if t1:
    label = 'bias' if inf > EPS else ('readout' if r364 <= EPS else 'ensemble size')
print(f'T1 fires: {t1}  N* = {Nstar}  label = {label}  (A1p N->inf frozen readout {inf:.3f})')
out['T1'] = dict(fires=t1, Nstar=Nstar, label=label, inf=inf)
print('== kappa at N=64 (frozen readout | untuned R1 1e-3 | pulse at kappa 1 | N->inf | A2 R1 | sat k*d/tmix | kernel TV)')
for k in (1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8, 16):
    a = med('A1p', key=None) if False else None
    f_ = med('A1p', 'primary', key, N=64, kappa=k, beta=1.0, kpulse=None)[0]
    u_ = med('A1p', 'primary', 'R1_0.001', N=64, kappa=k, beta=1.0, kpulse=None)[0]
    p_ = med('A1p', 'primary', key, N=64, kappa=k, beta=1.0, kpulse=1.0)[0]
    i_ = med('A1p', 'primary', f"R2_{FR['lam']}", N='inf', kappa=k, beta=1.0, kpulse=None)[0]
    a2 = med('A2', 'primary', 'R1_0.001', N=64, kappa=k, beta=1.0)[0]
    s_ = med('A1p', 'primary', 'sat', N='inf', kappa=k, beta=1.0, kpulse=None)[0]
    t_ = med('A1p', 'primary', 'ktv', N='inf', kappa=k, beta=1.0, kpulse=None)[0]
    print(f'k={k:7.4f} {f_:6.3f} | {u_:6.3f} | {p_:6.3f} | {i_:6.3f} | {a2:6.3f} | {s_:6.3f} | {t_:.3f}')
    out[f'kappa_{k}'] = dict(frozen=f_, untunedR1=u_, pulse_k1=p_, inf=i_, A2_R1=a2, sat=s_, ktv=t_)
print('== beta at kappa 1, N=64 (frozen | N->inf | A2 R1)')
for b in (0.5, 0.75, 1, 1.25, 1.5):
    f_ = med('A1p', 'primary', key, N=64, kappa=1.0, beta=b, kpulse=None)[0]
    i_ = med('A1p', 'primary', f"R2_{FR['lam']}", N='inf', kappa=1.0, beta=b, kpulse=None)[0]
    a2 = med('A2', 'primary', 'R1_0.001', N=64, kappa=1.0, beta=b)[0]
    print(f'b={b:5} {f_:6.3f} | {i_:6.3f} | {a2:6.3f}'); out[f'beta_{b}'] = dict(frozen=f_, inf=i_, A2_R1=a2)
disc = med('A1p', 'primary', 'R1_0.001', N='inf', kappa=1.0, beta=1.0, kpulse=None)[0] - med('A1', 'primary', 'R1_0.001', N='inf', kappa=1.0, beta=1.0)[0]
print(f'filtering-performance discrepancy (A1p inf - A1 inf, population readout, lam 1e-3): {disc:.3f}')
out['discrepancy'] = disc
json.dump(out, open('results/phys/p1b_summary.json', 'w'), indent=1)
