# s24: break-even energy of one native p-bit operation (assumed energy model s24.energy, Horowitz 2014 45 nm), post hoc on the
# s23 stage-3 runs: ELed2 against the cheapest standard planner whose mean planning error is at most ELed2's.
# Standard planners' arithmetic counted as float32 ('f') or as 16-bit integer ('i16', fixed-point values).
# usage: breakeven24.py ROOT SIZE KIND
import sys, os, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../followup6')); import s18, s24
root, size, kind = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ep = {}
for f in glob.glob(os.path.join(root, f'n{size}_r*', kind, 'q*_*.json')):
    e = json.load(open(f))
    if e.get('loss_post') is None or 'ops_post' not in e: continue
    q, a = os.path.basename(f)[:-5].split('_', 1); ep[(a, f.split(os.sep)[-3], q)] = e
keys = sorted({(m, q) for a, m, q in ep if a == 'vi_model'}); maps = sorted({m for m, _ in keys})
def tot(a, fn):
    v = []; er = []
    for m in maps:
        ks = [q for mm, q in keys if mm == m and (a, m, q) in ep]
        if not ks: return None, None
        v.append(np.mean([fn(ep[(a, m, q)]['ops_post']) for q in ks])); er.append(np.mean([ep[(a, m, q)]['loss_post'] - ep[('vi_model', m, q)]['loss_post'] for q in ks]))
    return float(np.mean(v)), float(np.mean(er))
def as_int(o):
    o = dict(o); o['imul'] = o['mul']; o['iadd'] = o['add']; return o
agents = sorted({a for a, _, _ in ep if a not in ('vi_model', 'vi_true', 'ELed2') and not a.startswith('S17')})
pb, errE = tot('ELed2', lambda o: o['pb_mac'] + o['pb_flip'])
print(f'== size {size} {kind}: ELed2 native ops {pb:.3g}, planning error {errE:+.5f}')
for L in (1, 2, 3):
    restE, _ = tot('ELed2', lambda o: s24.energy(o, 0.0, max(L, 1)))   # e_b = 0: everything but the native part (level 1: nothing)
    for mode in ('f', 'i16'):
        best = None
        for a in agents:
            fn = (lambda o: s24.energy(o, 0.0, max(L, 2))) if mode == 'f' else (lambda o: s24.energy(as_int(o), 0.0, max(L, 2), 16))
            E, er = tot(a, fn)
            if E is None or er > errE: continue
            if best is None or E < best[0]: best = (E, a)
        if best is None: print(f'  level {L} {mode}: no standard planner at ELed2 error'); continue
        eb = (best[0] - restE) / pb
        print(f'  level {L} std {mode:3s}: cheapest {best[1]} {best[0]:.3g} pJ; ELed2 rest {restE:.3g} pJ -> break-even e_b = '
              + (f'{eb:.3g} pJ = {eb / s24.E45["f32_mul"]:.2g} x f32 mul' if eb > 0 else 'none (the rest alone costs more)'))
