# s23 stage 3, supplementary (post hoc, decided after seeing that every planner's loss sits at the exact-model level):
# planning error = loss of the agent minus the loss of exact planning on the same learned table (vi_model), same episode;
# cost W1 per episode after the change; for ELed2 also the cost with the native p-bit work taken as free (layer 4, view 2).
# usage: analyze23_s3b.py ROOT SIZE KIND [sci]   (sci: print errors in scientific notation, for the English report)
import sys, os, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ops23
root, size, kind = sys.argv[1], int(sys.argv[2]), sys.argv[3]; SCI = len(sys.argv) > 4 and sys.argv[4] == 'sci'; F = '+.3e' if SCI else '+.5f'; NB = 2000; rng = np.random.default_rng(0)

ep = {}   # (agent, map, q) -> (loss, W1, W1 native free)
for f in glob.glob(os.path.join(root, f'n{size}_r*', kind, 'q*_*.json')):
    e = json.load(open(f))
    if e.get('loss_post') is None or 'ops_post' not in e: continue
    q, a = os.path.basename(f)[:-5].split('_', 1); m = f.split(os.sep)[-3]; o = e['ops_post']
    w1 = ops23.total(o, ops23.W1); nat = w1 - 2 * o.get('pb_mac', 0) - 2 * o.get('pb_flip', 0)   # one mul+add per MAC, one draw+compare per flip
    ep[(a, m, q)] = (e['loss_post'], w1, nat)
agents = sorted({a for a, _, _ in ep}); keys0 = sorted({(m, q) for a, m, q in ep if a == 'vi_model'})
maps = sorted({m for m, _ in keys0})

def per_map(a, col):
    """per map: mean over paired episodes of (value) and of (loss - loss of vi_model)"""
    out = {}
    for m in maps:
        ks = [q for mm, q in keys0 if mm == m and (a, m, q) in ep]
        if not ks: continue
        out[m] = (np.mean([ep[(a, m, q)][col] for q in ks]), np.mean([ep[(a, m, q)][0] - ep[('vi_model', m, q)][0] for q in ks]))
    return out

def boot(x):
    x = np.asarray(x); b = x[rng.integers(0, len(x), (NB, len(x)))].mean(1); return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)

print(f'== size {size}, course {kind}, {len(maps)} maps (post hoc) ==')
print('agent: planning error = loss - loss(vi_model) [mean, 95% CI over maps], cost W1 (mean over maps), maps')
R = {}
for a in agents:
    if a in ('vi_model', 'vi_true'): continue
    pm = per_map(a, 1)
    if len(pm) < len(maps): print(f'  {a:14s} incomplete ({len(pm)} maps)'); continue
    err = boot([v[1] for v in pm.values()]); cost = np.mean([v[0] for v in pm.values()]); R[a] = (err, cost)
    print(f'  {a:14s} err {err[0]:{F}} [{err[1]:{F}}, {err[2]:{F}}]  W1 {cost:.3g}')
if 'ELed2' in R:
    (e_m, e_lo, e_hi), c_e = R['ELed2']; c_nat = np.mean([v[0] for v in per_map('ELed2', 2).values()])
    print(f'ELed2 cost W1 {c_e:.3g}; with the native p-bit work free {c_nat:.3g} ({c_nat / c_e:.2f} of it)')
    ok = [(c, a) for a, ((m_, lo, hi), c) in R.items() if a not in ('ELed2',) and not a.startswith('S17') and m_ <= e_m]
    if ok:
        c, a = min(ok); print(f'cheapest standard planner with mean planning error <= that of ELed2: {a} W1 {c:.3g}; '
                              f'ELed2 / it = {c_e / max(c, 1):.3g} (as is), {c_nat / max(c, 1):.3g} (native free)')
