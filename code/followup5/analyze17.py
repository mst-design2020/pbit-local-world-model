"""s17 summary (plan v4.1). python analyze17.py DIR [--floor X]
Per episode: err = need-weighted model regret of the read-out action (main 1), split into before the change (steps < change),
the flag step (first flagged step at or after the change), and the 1st/2nd/3rd step after it; ticks_total (main 2).
Paired comparisons on the same (room, problem, repeat, kind)."""
import sys, os, json, glob, numpy as np, collections

D = sys.argv[1]; FLOOR = float(sys.argv[sys.argv.index('--floor') + 1]) if '--floor' in sys.argv else None
rows = {}
for f in glob.glob(os.path.join(D, 'n16_r*', '*', '*.json')):
    r = int(f.split('n16_r')[1].split('/')[0]); kind = f.split('/')[-2]; b = os.path.basename(f)[:-5]
    q, rep, ag = b.split('_', 2); e = json.load(open(f)); lg = e['log']; k0 = e['change']['step']
    err = [x.get('err', np.nan) for x in lg]
    pre = float(np.mean(err[:k0])) if k0 > 0 and len(err) >= 1 else np.nan
    ff = next((i for i, x in enumerate(lg) if i >= k0 and x['flag'] > 0), None)
    post = [float(err[ff + j]) if ff is not None and ff + j < len(err) else np.nan for j in range(4)]
    bres = float(np.mean([x.get('bres', np.nan) for x in lg[:k0]])) if k0 > 0 else np.nan
    rows[(r, q, rep, kind, ag)] = dict(pre=pre, f0=post[0], f1=post[1], f2=post[2], f3=post[3], tt=e['ticks_total'], warm=e['warm_ticks'],
                                        dl=e['deadline_frac'], bres=bres, lt=e['loss_true'], ok=e['reached'], ps0=e['psucc0_frozen_init'])
agents = sorted(set(k[4] for k in rows)); kinds = ['none', 'block', 'gust', 'drift']
print(f'episodes {len(rows)}')
print('\n== per agent x kind: mean err before / flag step / +1 / +2 / +3, ticks_total, warm, deadline-cut steps, Bellman residual before')
for kind in kinds:
    print(f'-- {kind}')
    for ag in agents:
        R = [v for k, v in rows.items() if k[3] == kind and k[4] == ag]
        if not R: continue
        m = lambda key: np.nanmean([x[key] for x in R]) if R else np.nan
        print(f'{ag:22s} n={len(R):3d} pre {m("pre"):.5f} f0 {m("f0"):.5f} f1 {m("f1"):.5f} f2 {m("f2"):.5f} f3 {m("f3"):.5f} '
              f'tt {m("tt"):7.0f} warm {m("warm"):6.0f} dl {m("dl"):.3f} bres {m("bres"):.5f} lt {m("lt"):.4f}')
cur_pre = [v['pre'] for k, v in rows.items() if k[4].startswith('cur_B') and not np.isnan(v['pre'])]
print(f'\nmedian err before the change, rule 1 (cur, counts), all kinds/settings: {np.median(cur_pre):.6f}  -> 1/10 = {np.median(cur_pre) / 10:.6f}')


def paired(a, b, key, kind, floor=None):
    xs = []
    for k, v in rows.items():
        if k[4] != a or k[3] != kind: continue
        w = rows.get(k[:4] + (b,))
        if w is None or np.isnan(v[key]) or np.isnan(w[key]): continue
        if floor is not None and w[key] <= floor: continue
        xs.append((v[key], w[key]))
    if not xs: return None
    x = np.array(xs); return len(x), x[:, 0].mean() / max(x[:, 1].mean(), 1e-12), float(np.median(x[:, 0] - x[:, 1]))


print('\n== paired ratios (mean of A / mean of B), same problem and repeat; n, ratio, median difference')
for set_ in ('B1C1_D2', 'B1C1_D8', 'B0C0_D2', 'B0C0_D8'):
    print(f'-- {set_}')
    for (a, b, key, lab) in [('res', 'cur', 'pre', 'stop  3/1 before'), ('res_q', 'cur_q', 'pre', 'stop  4/2 before'),
                             ('cur_q', 'cur', 'f0', 'read  2/1 flag  '), ('res_q', 'res', 'f0', 'read  4/3 flag  '),
                             ('res_q', 'cur', 'pre', 'both  4/1 before'), ('res_qb', 'res_q', 'f0', 'bank  5/4 flag  '),
                             ('res_qb', 'res_q', 'f1', 'bank  5/4 +1    '), ('res_qb', 'res_q', 'f2', 'bank  5/4 +2    '), ('res_qb', 'res_q', 'f3', 'bank  5/4 +3    '),
                             ('res', 'e01_q', 'tt', 'ticks 3/6       '), ('res_qb', 'res_q', 'tt', 'ticks 5/4       '), ('res_q', 'cur', 'tt', 'ticks 4/1       ')]:
        out = []
        for kind in kinds:
            p = paired(f'{a}_{set_}', f'{b}_{set_}', key, kind, FLOOR if key == 'pre' else None)
            out.append(f'{kind}:' + (f'{p[0]} {p[1]:.2f}' if p else '-'))
        print(f'{lab} ' + '  '.join(out))
