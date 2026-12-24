# s23 stage 3 (2026-12-24): ELed2 against standard planners at the same true loss (plans/PLAN_S23.md, B0/B1/B3).
# usage: analyze23_s3.py ROOT SIZE [KIND]   (KIND default block)
import sys, os, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ops23
root, size = sys.argv[1], int(sys.argv[2]); kind = sys.argv[3] if len(sys.argv) > 3 else 'block'
TARGETS = (0.00025, 0.0005, 0.001); MAIN = 0.0005; P_OK = 0.9; NB = 2000
FAM = {'VIj': 'std', 'VIgs': 'std', 'PSm': 'std', 'LRa': 'std', 'LRr': 'std', 'RTDP': 'rtdp', 'S17': 'pbit', 'F': 'pbit'}

rows = {}   # (agent, map) -> list of (loss, costW1, costW2, deadline_steps, steps)
for f in glob.glob(os.path.join(root, f'n{size}_r*', kind, 'q*_*.json')):
    e = json.load(open(f))
    if e.get('loss_post') is None or 'ops_post' not in e: continue
    b = os.path.basename(f)[:-5].split('_', 1)[1]
    if '_r' in b and b.rsplit('_r', 1)[1].isdigit(): b = b.rsplit('_r', 1)[0]
    m = f.split(os.sep)[-3]
    rows.setdefault((b, m), []).append((e['loss_post'], ops23.total(e['ops_post'], ops23.W1), ops23.total(e['ops_post'], ops23.W2),
                                       e['deadline'], e['steps'], e['ops_post']['rd'] + e['ops_post']['wr'], e['cpu_think']))
agents = sorted({a for a, _ in rows}); maps = sorted({m for _, m in rows})
M = {a: {m: np.mean(rows[(a, m)], 0) for m in maps if (a, m) in rows} for a in agents}
fam = lambda a: a.split('_')[0]

def point(a, mp, tgt, W):
    """mean cost over maps, and whether the share of maps with loss <= tgt reaches P_OK."""
    v = [M[a][m] for m in mp if m in M[a]]
    if len(v) < len(mp): return None, False
    v = np.array(v); return float(v[:, W].mean()), float((v[:, 0] <= tgt).mean()) >= P_OK

def best(family, mp, tgt, W):
    c = [point(a, mp, tgt, W) for a in agents if fam(a) == family]; c = [x for x, ok in c if ok and x is not None]
    return min(c) if c else None

def ratio(mp, tgt, W, against):
    ce, ok = point('ELed2', mp, tgt, W)
    if not ok or ce is None: return None, 'ELed2 misses the target'
    cs = [best(f, mp, tgt, W) for f in against]; cs = [x for x in cs if x is not None]
    if not cs: return None, 'no standard planner meets the target'
    return ce / min(cs), ''

print(f'== size {size}, course {kind}, {len(maps)} maps ==')
print('per agent (mean over maps): loss, ops W1, ops W2, bytes, CPU s, share of steps cut by the cap')
for a in agents:
    v = np.array([M[a][m] for m in maps if m in M[a]])
    print(f'  {a:14s} loss {v[:, 0].mean():.5f}  W1 {v[:, 1].mean():.3g}  W2 {v[:, 2].mean():.3g}  bytes {v[:, 5].mean():.3g}  cpu {v[:, 6].mean():.2f}  cut {v[:, 3].sum() / max(v[:, 4].sum(), 1):.3f}  maps {len(v)}')
rng = np.random.default_rng(23)
for tgt in TARGETS:
    print(f'-- target loss <= {tgt} on >= {int(P_OK * 100)}% of maps' + ('  (main)' if tgt == MAIN else ''))
    for fm in ('ELed2',) + tuple(sorted({fam(a) for a in agents if FAM.get(fam(a)) in ('std', 'rtdp')})):
        c = point('ELed2', maps, tgt, 1) if fm == 'ELed2' else (best(fm, maps, tgt, 1), None)
        print(f'   B0 {fm:6s}', 'meets, cost W1 %.3g' % c[0] if c[0] is not None and (fm != 'ELed2' or c[1]) else 'target not met')
    for W, wn in ((1, 'W1'), (2, 'W2')):
        for against, lab in ((('VIj', 'VIgs', 'PSm', 'LRa', 'LRr'), 'VI/PS/LRTDP'), (('RTDP',), 'RTDP')):
            r0, why = ratio(maps, tgt, W, against)
            if r0 is None: print(f'   B1 {wn} vs {lab}: {why}'); continue
            bs = []
            for _ in range(NB):
                mp = list(rng.choice(maps, len(maps))); r, _w = ratio(mp, tgt, W, against)
                if r is not None: bs.append(r)
            lo, hi = np.percentile(bs, [5, 95]) if bs else (np.nan, np.nan)
            verdict = 'fewer' if hi < 1 else ('more' if lo > 1 else 'not distinguishable at this size')
            print(f'   B1 {wn} vs {lab}: ELed2 / best = {r0:.3g}  one-sided 95% bounds [{lo:.3g}, {hi:.3g}]  ({len(bs)}/{NB} resamples defined)  -> {verdict}')
