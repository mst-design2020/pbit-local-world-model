"""s17 curve test (plan_curve.md): python analyze_curve.py DIR16MAIN DIRSIZE. Kind none, problems 1-6, repeat 0, rooms 4-6, D=8n, B1C1."""
import sys, os, json, glob, numpy as np
EPS = [('cur_q_B1C1_D8', 0.3), ('e01_q_B1C1_D8', 0.1), ('e003_q_B1C1_D8', 0.03)]
DEL = [('res_q_B1C1_D8', 0.05), ('res_q_d025_B1C1_D8', 0.025), ('res_q_d0125_B1C1_D8', 0.0125)]
CAP = {16: 4096, 24: 9216}
def point(size, ag):
    xs = []
    for D in (sys.argv[1], sys.argv[2]) if size == 16 else (sys.argv[2],):
        for r in (4, 5, 6):
            for q in range(1, 7):
                f = os.path.join(D, f'n{size}_r{r}', 'none', f'q{q}_rep0_{ag}.json')
                if os.path.exists(f) and not any(x[0] == (r, q) for x in xs):
                    e = json.load(open(f)); k0 = e['change']['step']
                    xs.append(((r, q), float(np.mean([x['err'] for x in e['log'][:k0]])), e['ticks_total'], e['warm_ticks'] >= CAP[size]))
    if not xs: return 0, np.nan, np.nan, np.nan
    return len(xs), np.mean([x[1] for x in xs]), np.mean([x[2] for x in xs]), np.mean([x[3] for x in xs])
ok_all = True
for size in (16, 24):
    E = [(p,) + point(size, a) for a, p in EPS]; Dl = [(p,) + point(size, a) for a, p in DEL]
    if min(e[1] for e in E + Dl) == 0: print(f'== {size}x{size}: no data, skipped'); ok_all = False; continue
    print(f'== {size}x{size}')
    for name, pts in (('eps', E), ('delta', Dl)):
        for p, n, err, tt, cap in pts: print(f'  {name} {p:<7} n={n:2d} ticks {tt:7.0f} err {err:.5f} cap-hit {cap:.2f}')
    lx = np.log([e[3] for e in E]); ey = np.array([e[2] for e in E]); o = np.argsort(lx)
    wins = 0
    for p, n, err, tt, cap in Dl:
        ref = float(np.interp(np.log(tt), lx[o], ey[o]))   # outside the eps range: the end point
        ratio = err / ref; wins += ratio <= 0.9
        print(f'  delta {p}: err / eps-line at the same ticks = {err:.5f} / {ref:.5f} = {ratio:.2f}')
    verdict = 'below' if wins >= 2 else ('above' if sum(1 for p, n, err, tt, cap in Dl if err / float(np.interp(np.log(tt), lx[o], ey[o])) > 1.1) >= 2 else 'about equal')
    print(f'  -> {verdict} ({wins} of 3 points at <= 0.9)'); ok_all &= wins >= 2
print('judgement:', 'pass' if ok_all else 'fail')
