"""Post-hoc (after review): landscape-bootstrap of the whole break-even decision c* (P1d result)."""
import json, numpy as np
R = json.load(open('results/phys/p1d_eval.json')); FR = json.load(open('results/phys/p1d_frozen.json'))
EPS = 0.1; NG = (4, 8, 16, 32, 64); MS = (1, 2, 4, 8, 16); NP = (8, 16, 32, 64, 128, 256, 512, 1024)
ls = sorted({r['ls'] for r in R})
def mat(kind, N, key):
    d = {r['ls']: r[key] for r in R if r['kind'] == kind and r['N'] == N and r['reg'] == 'primary' and r['kappa'] == 1.0}
    return np.array([d[a] for a in ls])
P = {(N, m): mat('probe', N, f"R6m{m}_{FR['R6_lam'][f'{N}_{m}']}") for N in NG for m in MS}
Mm = {N: mat('members', N, f"R1_{FR['R1_lam'][str(N)]}") for N in NP}
rng = np.random.default_rng(20261231); cs = []
for _ in range(10000):
    idx = rng.integers(0, len(ls), len(ls))
    Bm = next((N for N in NP if np.median(Mm[N][idx]) <= EPS), None)
    ok = [(N, m) for (N, m), v in P.items() if np.median(v[idx]) <= EPS]
    if Bm is None or not ok: cs.append(np.nan); continue
    # c* = largest c with min N(1+cm) <= Bm
    c = max(((Bm / N - 1) / m) for N, m in ok)
    cs.append(min(c, np.inf))
cs = np.array(cs); f = np.isfinite(cs)
print(f'c* bootstrap: median {np.median(cs[f]):.3f}, 95% [{np.quantile(cs[f], .025):.3f}, {np.quantile(cs[f], .975):.3f}], undefined {np.mean(~f):.2%}, c*>=1 {np.mean(cs[f] >= 1):.2%}')
