"""T2a sensitivity (descriptive, after the judgement; plan section 7 / line 90): E-itab (table looked up by log-rho
interpolation, itab_est) against E-tab and E-b* on the first NSEED evaluation seeds. Same ratio and paired seed-block
bootstrap as analyze_t2.py. Also reports how often the interpolated b differs from the nearest-point b
(on the 8 evaluation rho the two can still differ because the lookup uses the estimated median, not the true rho).
Usage: analyze_t2_itab.py NSEED SEED0 NBOOT BOOTSEED  -> results/dw/t2/itab_summary.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ex2stats import boot_idx
ROOT = os.path.join(HERE, '..', '..', 'results', 'dw', 't2')
N, S0, NB, BS = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SEEDS = list(range(S0, S0 + N))
F2 = json.load(open(os.path.join(ROOT, 'frozen_t2.json')))
FZ = json.load(open(os.path.join(HERE, '..', '..', 'results', 'dw', 'ex2', 'frozen.json')))
RH = sorted(float(r) for r in FZ['table'])
SRC = {'Eitab': ('itab', 'itab_est'), 'Etab': ('eval', 'tab_est'), 'Ebs': ('eval', 'bstar')}
X, B = {}, {}
for a, (d, bm) in SRC.items():
    rows, brow = [], []
    for i in SEEDS:
        row, bb = [], []
        for r in RH:
            f = os.path.join(ROOT, d, '%s_r%g_i%d.json' % (a, r, i))
            if not os.path.exists(f):
                sys.exit('missing ' + f)
            m = json.load(open(f))['methods']['WGT1024g']; env = m['t2']['env']
            if env['DW_T2_PRED'] != 'est' or env['DW_T2_B'] != bm or env['DW_T2_KAPPA'] != F2['kappa'] or env['DW_T2_CAL'] != F2['cal']:
                sys.exit('setting mismatch ' + f)
            row.append(m['Rmean']); bb.append(m['t2'].get('b'))
        rows.append(row); brow.append(bb)
    X[a] = np.array(rows); B[a] = brow
idx = boot_idx(np.random.RandomState(BS), N, NB)


def ratio(A, Bm):
    L = np.log(A.mean(0) / Bm.mean(0)); Lb = np.log(A[idx].mean(1) / Bm[idx].mean(1))
    return dict(G=float(np.exp(L.mean())), ci95=[float(np.quantile(np.exp(Lb.mean(1)), q)) for q in (.025, .975)],
                per_rho={'%g' % r: dict(ratio=float(np.exp(L[j])), ci95=[float(np.quantile(np.exp(Lb[:, j]), q)) for q in (.025, .975)])
                         for j, r in enumerate(RH)})


diff = None
try:
    diff = {'%g' % r: float(np.mean([np.mean(np.array(B['Eitab'][s][j]) != np.array(B['Etab'][s][j])) for s in range(N)]))
            for j, r in enumerate(RH)}
except Exception:
    pass
out = dict(descriptive=True, after_judgement=True, seeds=[S0, S0 + N - 1], nboot=NB, bootseed=BS,
           Eitab_over_Etab=ratio(X['Eitab'], X['Etab']), Eitab_over_Ebs=ratio(X['Eitab'], X['Ebs']),
           Etab_over_Ebs_same_seeds=ratio(X['Etab'], X['Ebs']), share_days_b_differs=diff)
json.dump(out, open(os.path.join(ROOT, 'itab_summary.json'), 'w'), indent=1)
for k in ('Eitab_over_Etab', 'Eitab_over_Ebs', 'Etab_over_Ebs_same_seeds'):
    v = out[k]; print(k, round(v['G'], 3), [round(x, 3) for x in v['ci95']], {r: round(p['ratio'], 3) for r, p in v['per_rho'].items()})
print('b differs', diff)
