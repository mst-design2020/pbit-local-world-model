import json, glob, sys
import numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else 'out/c1'
R = [json.load(open(f)) for f in sorted(glob.glob(d + '/c1_*.json'))]
print('problems', len(R))
def f(x, k=3):
    return '-' if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f'{x:.{k}g}' if isinstance(x, float) else str(x))
meths = ['G1', 'PB1', 'PB4', 'PB16', 'PS0.05', 'PS0.2', 'PS0.5', 'PS1.0', 'BK', 'MF']
for bt in (1.0, 4.0, 16.0):
    for N in (12, 24):
        rs = [r for r in R if r['bt'] == bt and r['N'] == N]
        if not rs: continue
        print(f'\n== bt={bt} N={N} ({len(rs)} worlds)')
        for m in meths:
            row = []
            for key in ('err_cov', 'err_mean', 'regret', 'ess_per_work', 'ess_per_round', 'valid_frac', 'reached'):
                vals = [r[m].get(key) for r in rs if m in r]
                vals = [v for v in vals if v is not None and not (isinstance(v, float) and not np.isfinite(v))]
                if not vals: row.append(f'{key}=-'); continue
                if isinstance(vals[0], bool):
                    row.append(f'{key}={sum(vals)}/{len(vals)}')
                else:
                    row.append(f'{key}={f(float(np.median(vals)))}[{f(float(min(vals)))},{f(float(max(vals)))}]')
            print(f'{m:7s}', ' '.join(row))
        # ratios
        bkg = [r['BK']['ess_per_work'] / r['G1']['ess_per_work'] for r in rs]
        print('BK/G1 ess_per_work', [f(x) for x in bkg])
        for q in ('0.05', '0.2', '0.5', '1.0'):
            sp = [r['PS' + q]['ess_per_round'] / r['G1']['ess_per_update'] for r in rs]
            print(f'PS{q} ess/round over G1 ess/update', [f(x) for x in sp], 'err_cov', [f(r['PS' + q]['err_cov']) for r in rs])
