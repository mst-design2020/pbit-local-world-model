# s20 main analysis (plan v2.1, sims/e22/s20/PLAN_S20.md): map-level bootstrap of ELp vs S17 (and ablations).
import json, os, sys, numpy as np
from math import comb
ROOT = sys.argv[1] if len(sys.argv) > 1 else '/tmp/s20main'
MAPS = range(int(sys.argv[2]), int(sys.argv[3]) + 1) if len(sys.argv) > 3 else range(149, 161); B = 2000
MAIN = sys.argv[4] if len(sys.argv) > 4 else 'ELp'   # s21: ELs


def load(n, m, kind, ag):
    d = f'{ROOT}/n{n}_r{m}/{kind}'; out = {}
    if not os.path.isdir(d): return out
    for f in os.listdir(d):
        if not f.endswith('.json'): continue
        stem = f[:-5]; q, rest = stem.split('_', 1); rep = 0
        if rest.endswith('_r1'): rest, rep = rest[:-3], 1
        if rest == ag: out[(q, rep)] = json.load(open(os.path.join(d, f)))
    return out


def per_map(n, kind, a, b):
    """per map: (sum upd a, sum upd b, sum ticks a, b, mean loss a, b, cpu rule a, cpu step a, deadline a, b, steps), paired episodes only"""
    rows = {}
    for m in MAPS:
        A, Bb = load(n, m, kind, a), load(n, m, kind, b)
        keys = [k for k in A if k in Bb and A[k]['loss_post'] is not None and Bb[k]['loss_post'] is not None]
        if not keys: continue
        f = lambda E, x: sum(E[k][x] for k in keys)
        rows[m] = dict(ua=f(A, 'updates_post'), ub=f(Bb, 'updates_post'), ta=f(A, 'ticks_post'), tb=f(Bb, 'ticks_post'),
                       la=np.mean([A[k]['loss_post'] for k in keys]), lb=np.mean([Bb[k]['loss_post'] for k in keys]),
                       ca=f(A, 'cpu_think'), sa=f(A, 'cpu_step'), cb=f(Bb, 'cpu_think'), sb=f(Bb, 'cpu_step'),
                       da=f(A, 'deadline'), db=f(Bb, 'deadline'), st=sum(A[k]['steps'] for k in keys), stb=sum(Bb[k]['steps'] for k in keys), k=len(keys))
    return rows


def boot(rows, stat, rng):
    ms = list(rows); v = []
    for _ in range(B):
        s = [rows[ms[i]] for i in rng.integers(0, len(ms), len(ms))]; v.append(stat(s))
    return np.array(v)


def summarize(n, kind, a, b, rng):
    rows = per_map(n, kind, a, b)
    if not rows: return None
    R = list(rows.values())
    ratio = lambda s: sum(r['ua'] for r in s) / max(sum(r['ub'] for r in s), 1)
    tratio = lambda s: sum(r['ta'] for r in s) / max(sum(r['tb'] for r in s), 1)
    diff = lambda s: np.mean([r['la'] - r['lb'] for r in s])
    br, bd, bt = boot(rows, ratio, rng), boot(rows, diff, rng), boot(rows, tratio, rng)
    d = [r['la'] - r['lb'] for r in R]; pos = sum(x > 1e-12 for x in d); neg = sum(x < -1e-12 for x in d); nn = pos + neg
    psign = sum(comb(nn, i) for i in range(pos, nn + 1)) / 2 ** nn if nn else 1.0   # one-sided: a worse more often
    cpu_rule_a = sum(r['ca'] - r['sa'] for r in R); cpu_step_a = sum(r['sa'] for r in R); cpu_b = sum(r['cb'] for r in R)
    return dict(maps=len(R), eps=sum(r['k'] for r in R), upd_ratio=ratio(R), upd_up95=float(np.percentile(br, 95)),
                tick_ratio=tratio(R), tick_ci=np.percentile(bt, [2.5, 97.5]).round(3).tolist(),
                loss_a=float(np.mean([r['la'] for r in R])), loss_b=float(np.mean([r['lb'] for r in R])),
                loss_diff=diff(R), loss_diff_up95=float(np.percentile(bd, 95)), worse_maps=pos, better_maps=neg, p_sign_worse=psign,
                cpu_rule_a=cpu_rule_a, cpu_step_a=cpu_step_a, cpu_think_b=cpu_b,
                deadline_a=sum(r['da'] for r in R) / max(sum(r['st'] for r in R), 1), deadline_b=sum(r['db'] for r in R) / max(sum(r['stb'] for r in R), 1),
                per_map={m: (round(r['ua'] / max(r['ub'], 1), 3), round(r['la'] - r['lb'], 5)) for m, r in rows.items()})


if __name__ == '__main__':
    rng = np.random.default_rng(20)
    out = {}
    for n in (16, 24):
        for kind in ('block', 'none', 'mild'):
            for a in (MAIN, 'ELp', 'ELed', 'ELp0', 'ELpm', 'S17_d0.05', 'S17_d0.0125') if MAIN != 'ELp' else ('ELp', 'ELed', 'ELp0', 'ELpm', 'S17_d0.05', 'S17_d0.0125'):
                s = summarize(n, kind, a, 'S17_d0.025', rng)
                if s is None: continue
                out[f'{n}_{kind}_{a}'] = s
                print(f"{n} {kind:5s} {a:11s} maps {s['maps']:2d} eps {s['eps']:3d} upd {s['upd_ratio']:.3f} (up95 {s['upd_up95']:.3f}) "
                      f"ticks {s['tick_ratio']:.3f} loss {s['loss_a']:.5f} vs {s['loss_b']:.5f} diff {s['loss_diff']:+.5f} (up95 {s['loss_diff_up95']:+.5f}) "
                      f"worse/better maps {s['worse_maps']}/{s['better_maps']} p {s['p_sign_worse']:.3f} cpu rule/step {s['cpu_rule_a']:.0f}/{s['cpu_step_a']:.0f} S17 {s['cpu_think_b']:.0f} "
                      f"deadline {s['deadline_a']:.3f}/{s['deadline_b']:.3f}")
    for n in (16, 24):
        k = f'{n}_block_{MAIN}'
        if k in out:
            s = out[k]; ok = s['upd_up95'] < 0.9 and s['loss_diff_up95'] <= 0.0005
            print(f'MAIN {n}: upd up95 {s["upd_up95"]:.3f} < 0.9 and loss diff up95 {s["loss_diff_up95"]:+.5f} <= 0.0005 ->', 'O' if ok else 'X')
    # calibration of the predicted action gap (ELp, all courses)
    z = []
    for root, _, fs in os.walk(ROOT):
        for f in fs:
            if f.endswith('.json') and '_' in f and (f.split('_', 1)[1].startswith(MAIN + '.') or f.split('_', 1)[1].startswith(MAIN + '_r')):
                for x in json.load(open(os.path.join(root, f)))['seq']:
                    if x.get('sg', 0) > 0: z.append((x['mgap'] - x['gp']) / x['sg'])
    if z: z = np.array(z); print('calib z (ELp): n %d mean %.2f sd %.2f pct5/50/95 %s' % (len(z), z.mean(), z.std(), np.percentile(z, [5, 50, 95]).round(2)))
    json.dump(out, open(os.path.join(ROOT, 'summary20.json'), 'w'), default=float, indent=1)
