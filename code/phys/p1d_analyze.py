"""Summarise results/phys/p1d_eval.json (plan v1.2). Medians over landscapes 61-84, bootstrap 95% CI."""
import json, numpy as np
from collections import Counter
R = json.load(open('results/phys/p1d_eval.json')); FR = json.load(open('results/phys/p1d_frozen.json'))
EPS = 0.1; NG = (4, 8, 16, 32, 64); MS = (1, 2, 4, 8, 16); NP = (8, 16, 32, 64, 128, 256, 512, 1024)
rng = np.random.default_rng(20261231)
def vals(kind, N, key, reg='primary', k=1.0):
    rows = sorted([r for r in R if r['kind'] == kind and r['N'] == N and r['reg'] == reg and r['kappa'] == k], key=lambda r: r['ls'])
    return np.array([r[key] for r in rows]), [r['ls'] for r in rows]
def summ(v):
    b = np.median(rng.choice(v, (10000, len(v))), axis=1)
    return float(np.median(v)), float(np.quantile(b, .025)), float(np.quantile(b, .975)), float(np.mean(v <= EPS))
out = {}; per_ls = {}
print('== probes R6 (frozen lambda per N,m): median [95% CI] pass-fraction')
for N in NG:
    for m in MS:
        key = f"R6m{m}_{FR['R6_lam'][f'{N}_{m}']}"
        v, ls = vals('probe', N, key); s = summ(v); out[f'R6_{N}_{m}'] = s
        for a, x in zip(ls, v): per_ls.setdefault(a, {})[('p', N, m)] = x
        r3 = np.median(vals('probe', N, 'R3_0.001')[0])
        print(f'N={N:3} m={m:2} chains={N*(1+m):5}: {s[0]:.3f} [{s[1]:.3f},{s[2]:.3f}] pass {s[3]:.2f}   (R3 {r3:.3f})')
print('== members only: R1 (frozen lambda per N\'), R2 (P1c frozen)')
for N in NP:
    v, ls = vals('members', N, f"R1_{FR['R1_lam'][str(N)]}"); s = summ(v); out[f'M_{N}'] = s
    for a, x in zip(ls, v): per_ls.setdefault(a, {})[('m', N)] = x
    s2 = summ(vals('members', N, 'R2_0.01')[0]); out[f'M2_{N}'] = s2
    print(f"N'={N:5}: R1 {s[0]:.3f} [{s[1]:.3f},{s[2]:.3f}] pass {s[3]:.2f} | R2 {s2[0]:.3f}")
mstar = next((m for m in MS if out[f'R6_64_{m}'][0] <= EPS), None)
m16 = next((m for m in MS if out[f'R6_16_{m}'][0] <= EPS), None)
print(f'T1d gate (N=64): m* = {mstar} -> {"pass" if mstar else "FIRES"};  harder check N=16: m* = {m16}')
out['T1d'] = dict(mstar=mstar, m16=m16)
Bmem = next((N for N in NP if out[f'M_{N}'][0] <= EPS), None)
def Bp(c):
    ok = [N * (1 + c * m) for N in NG for m in MS if out[f'R6_{N}_{m}'][0] <= EPS]
    return min(ok) if ok else None
cs = np.linspace(0, 1, 1001); cstar = None
for c in cs:
    b = Bp(c)
    if b is not None and Bmem is not None and b >= Bmem: cstar = float(c); break
print(f'B_mem = {Bmem}; B_probe(c): ' + ', '.join(f'c={c}:{Bp(c)}' for c in (0.05, 0.1, 0.25, 0.5, 1.0)) + f'; break-even c* = {cstar} (probes cheaper below c*)')
out['cost'] = dict(Bmem=Bmem, Bp={str(c): Bp(c) for c in (0.05, 0.1, 0.25, 0.5, 1.0)}, cstar=cstar)
for c in (0.25, 1.0):
    cnt = Counter()
    for a, d in per_ls.items():
        best = None
        for kk, x in d.items():
            if x > EPS: continue
            cost = kk[1] * (1 + c * kk[2]) if kk[0] == 'p' else kk[1]
            if best is None or cost < best[0]: best = (cost, kk)
        cnt[str(best[1]) if best else 'none'] += 1
    print(f'cheapest per landscape at c={c}:', dict(cnt.most_common(6))); out[f'stab_{c}'] = dict(cnt)
print('== R6 by gap tercile (N=64): lo / mid / hi')
for m in MS:
    l = FR['R6_lam'][f'64_{m}']
    t = [np.median(vals('probe', 64, f'R6m{m}_{l}_{x}')[0]) for x in ('lo', 'mid', 'hi')]
    print(f'm={m:2}: ' + ' / '.join(f'{x:.3f}' for x in t)); out[f'gap_{m}'] = t
print('== secondary regime N=64 and kappa 1/2, 2 at N=64 (R6)')
for m in MS:
    key = f"R6m{m}_{FR['R6_lam'][f'64_{m}']}"
    a = np.median(vals('probe', 64, key, 'secondary')[0]); b = np.median(vals('probe', 64, key, k=0.5)[0]); c = np.median(vals('probe', 64, key, k=2.0)[0])
    print(f'm={m:2}: secondary {a:.3f} | kappa 1/2 {b:.3f} | kappa 2 {c:.3f}'); out[f'sec_k_{m}'] = [a, b, c]
json.dump(out, open('results/phys/p1d_summary.json', 'w'), indent=1, default=str)
