"""Sensitivity analysis after the report review: TS3 and TS4 primary conditions re-run with the observation-noise
matrix seeded by (repetition, instance) (TS_NOISE_PER_INSTANCE=1). Same instances, same thresholds and the same
judgement rules as analyze_ts3.py / analyze_ts4.py; only methods with ops <= G16 (and PCFTP for V1) were re-run.
usage: analyze_noise_sens.py TS3_DIR TS4_DIR OUT_JSON"""
import json, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_ts2 import tint as _tint


def tint(v):
    return tuple(float(np.exp(x)) for x in _tint(v, 0.95))


def load(D):
    data = {}
    for f in sorted(glob.glob(os.path.join(D, 'n16_mid_J1.2_i*.json'))):
        d = json.load(open(f)); reps = list(d['reps'].values())
        data[d['inst']] = {m: (np.mean([r[m]['R'] for r in reps]), np.mean([r[m]['ops_total'] for r in reps]) / d['T'])
                           for m in reps[0] if m != 'OR'}
    common = set.intersection(*[set(v) for v in data.values()])
    insts = sorted(data)
    lR = {m: np.log(np.array([data[i][m][0] for i in insts])) for m in common}
    op = {m: np.array([data[i][m][1] for i in insts]) for m in common}
    return np.array(insts), lR, op


def split_test(insts, lR, op, target, OTH, thr):
    out = []
    for sel in (1, 0):
        S = insts % 2 == sel; T = ~S
        cand = [m for m in lR if OTH(m) and op[m][S].mean() <= op['G16'][S].mean()]
        comp = min(cand, key=lambda m: lR[m][S].mean())
        r, lo, hi = tint(lR[target][T] - lR[comp][T])
        out.append(dict(sel=sel, comp=comp, ratio=r, ci=[lo, hi], win=bool(hi < thr)))
    return out


res = {}
OTH = lambda m: m.startswith('SW') or m.startswith('SMC') or m in ('MF', 'PM', 'ENS8', 'IND', 'HIND')
i3, l3, o3 = load(sys.argv[1])
res['TS3'] = dict(n=len(i3), test=split_test(i3, l3, o3, 'G16', OTH, 0.95),
                  geoR={m: float(np.exp(l3[m].mean())) for m in l3})
i4, l4, o4 = load(sys.argv[2])
r, lo, hi = tint(l4['G1'] - l4['PCFTP'])
OTH4 = lambda m: m.startswith('SW') or m.startswith('SMC') or m in ('MF', 'IND')
res['TS4'] = dict(n=len(i4), V1=dict(ratio=r, ci=[lo, hi], pass_=bool(hi < 1.05)),
                  V2=split_test(i4, l4, o4, 'G1', OTH4, 0.95),
                  G16_PCFTP=list(tint(l4['G16'] - l4['PCFTP'])),
                  geoR={m: float(np.exp(l4[m].mean())) for m in l4})
json.dump(res, open(sys.argv[3], 'w'), indent=1)
print(json.dumps(res, indent=1))
