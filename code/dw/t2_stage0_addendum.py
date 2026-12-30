"""Descriptive addendum to stage 0 (does not change stage0_summary.json or the frozen values).
Per rho, kappa from frozen_t2.json, days >= DAY0, arms Ebs+Etab pooled:
raw and calibrated mean (log median - log rho), share of days whose table entry differs from the true-rho entry,
and the spread of the per-day observed fraction.  Usage: t2_stage0_addendum.py 300"""
import json, os, sys, glob
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t2est import table_b, load_frozen
_, TR, TB, _, _ = load_frozen()   # EX2 frozen table, read the same way as the runs
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'dw')
DAY0 = int(sys.argv[1])
F2 = json.load(open(os.path.join(ROOT, 't2', 'frozen_t2.json')))
kq = str(float(F2['kappa']))
c = None if F2['cal'] == 'none' else [float(v) for v in F2['cal'].replace(':', ',').split(',')]
raw, cal, wrong, of = defaultdict(list), defaultdict(list), defaultdict(list), []
for f in sorted(glob.glob(os.path.join(ROOT, 't2', 'stage0', 'E*_r*_i*.json'))):
    v = json.load(open(f)); t = list(v['methods'].values())[0]['t2']
    lr = np.array(t['grid_lr']); m = lr[np.array(t['kq'][kq])[DAY0:, 0]]; r = v['rho']
    mc = m if c is None else c[0] + c[1] * m
    raw[r].append(np.mean(m - np.log(r))); cal[r].append(np.mean(mc - np.log(r)))
    bt = table_b(r, TR, TB)
    wrong[r].append(np.mean([table_b(float(np.exp(x)), TR, TB) != bt for x in mc]))
    of.extend(t['obsfrac'])
out = dict(day0=DAY0, kappa=F2['kappa'], cal=F2['cal'],
           raw_log_bias={'%g' % r: float(np.mean(raw[r])) for r in sorted(raw)},
           cal_log_bias={'%g' % r: float(np.mean(cal[r])) for r in sorted(cal)},
           wrong_table_share={'%g' % r: float(np.mean(wrong[r])) for r in sorted(wrong)},
           obsfrac_min=float(np.min(of)), obsfrac_max=float(np.max(of)))
json.dump(out, open(os.path.join(ROOT, 't2', 'stage0_addendum.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
