"""c4 screen (PLAN_C4_screen.md): does the mean-best one-link improvement differ from the tail-best one? exact only."""
import os
import sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1
from c3 import Small

def dist(sm, beta, t0, cap):
    b = 0.15 * t0 * cap ** -4.0
    lw = sm.lm - beta * ((sm.L * t0).sum(1) + (b * sm.S4).sum(1)); p = np.exp(lw - lw.max()); return p / p.sum()

def wquant(v, p, q):
    o = np.argsort(v); c = np.cumsum(p[o]); return v[o][np.searchsorted(c, q)]

def cvar(v, p, a=0.9):
    o = np.argsort(v)[::-1]; c = np.cumsum(p[o]); k = np.searchsorted(c, 1 - a) + 1
    w = p[o][:k].copy(); w[-1] -= c[k - 1] - (1 - a); return float((v[o][:k] * w).sum() / (1 - a))

def world(seed, bt):
    w = c1.make_world(seed, 24); beta = bt / w['tbar']; t0 = w['t0'].astype(float); cap0 = w['cap'].astype(float)
    sm = Small(w); L = sm.L.astype(float)
    var = sm.L.max(0) > sm.L.min(0)
    def stats(cap):
        T = (L * t0 * (1 + 0.15 * (L / cap) ** 4)).sum(1); V = (L / cap).max(1); return T, V
    p0 = dist(sm, beta, t0, cap0); T0, V0 = stats(cap0)
    thr = {q: (wquant(V0, p0, q), wquant(T0, p0, q)) for q in (0.75, 0.9, 0.95)}
    rows = []
    for e in np.where(var)[0]:
        cap = cap0.copy(); cap[e] *= 1.5
        p = dist(sm, beta, t0, cap); T, V = stats(cap)
        r = dict(e=int(e), mean=float(p @ T), cvar=cvar(T, p))
        for q, (vq, tq) in thr.items():
            r[f'pV{q}'] = float(p[V > vq].sum()); r[f'pT{q}'] = float(p[T > tq].sum())
        rows.append(r)
    im = int(np.argmin([r['mean'] for r in rows]))
    out = dict(seed=seed, bt=bt, n_actions=len(rows), mean_best=rows[im]['e'])
    for k in ['cvar'] + [f'p{x}{q}' for x in 'VT' for q in (0.75, 0.9, 0.95)]:
        vals = np.array([r[k] for r in rows]); ib = int(np.argmin(vals)); reg = float(vals[im] - vals[ib])
        tol = 0.01 * vals[ib] if k == 'cvar' else 0.01
        out[k] = dict(best=rows[ib]['e'], regret=reg, disagree=bool(ib != im and reg > tol))
    out['rows'] = rows
    return out

if __name__ == '__main__':
    res = []
    for seed in range(501, 521):
        for bt in (1.0, 4.0):
            res.append(world(seed, bt))
    json.dump(res, open(sys.argv[1], 'w'), indent=1)
    n = len(res)
    for k in ['pV0.9', 'cvar', 'pT0.9', 'pV0.75', 'pV0.95', 'pT0.75', 'pT0.95']:
        d = [r for r in res if r[k]['disagree']]
        print(k, f'disagree {len(d)}/{n}', 'worlds', len({r["seed"] for r in d}),
              'by bt', {bt: sum(r['bt'] == bt for r in d) for bt in (1.0, 4.0)},
              'regret med (disagree)', round(float(np.median([r[k]['regret'] for r in d])), 4) if d else None,
              'max', round(max(r[k]['regret'] for r in res), 4))
