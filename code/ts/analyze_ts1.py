"""Decision analysis for TS1 (plan section 7). usage: python analyze_ts1.py RESULT_DIR [B=2000]
T2 (3x3, 8x8): CI of mean(R_PCFTP - R_EX) inside +-5% of mean R_EX, in >= 2/3 of the 8 conditions.
T1 (3x3, 8x8): sum R_EX / sum R_IND <= 0.8 and CI upper < 1, in >= 2/3 of the 8 conditions.
T3 (8x8, 16x16): no other method point q, with ops inside the p-bit range, has
     R_q < 0.95 * R_pbit_envelope(ops_q) with the CI of (R_q - 0.95 R_env) entirely below 0,
     in >= 2/3 of the 8 conditions. Cluster bootstrap over instances (reps kept together).
"""
import sys, os, json, glob
import numpy as np

D = sys.argv[1]
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
PBIT = ['PCFTP', 'PWARM', 'G1', 'G2', 'G4', 'G8', 'G16', 'G32']
EXCL = {'OR', 'GR'}
rng = np.random.default_rng(0)

units = {}
for f in sorted(glob.glob(os.path.join(D, 'n*_main.json'))):
    d = json.load(open(f))
    key = (d['n'], d['snr'], d['J'])
    units.setdefault(key, []).append(d)


def arrays(ds, m, field='R'):
    """instances x reps array"""
    return np.array([[d['reps'][r][m][field] if field == 'R' else d['reps'][r][m]['ops_total'] / 300.0
                      for r in sorted(d['reps'], key=int)] for d in ds])


def boot_idx(k):
    return rng.integers(0, k, size=(B, k))


out = {'T2': {}, 'T1': {}, 'T3': {}, 'table': {}}
for key, ds in sorted(units.items()):
    n, snr, J = key
    methods = list(ds[0]['reps']['0'].keys())
    I = len(ds)
    bi = boot_idx(I)
    R = {m: arrays(ds, m) for m in methods}
    O = {m: arrays(ds, m, 'ops') for m in methods}
    tag = '%dx%d_%s_J%g' % (n, n, snr, J)
    out['table'][tag] = {m: dict(R=float(R[m].mean()), ops_per_round=float(O[m].mean())) for m in methods}
    out['table'][tag]['_instances'] = I
    out['table'][tag]['_reps'] = int(R[methods[0]].shape[1])
    if n in (3, 8) and 'EX' in R:
        d_ = (R['PCFTP'] - R['EX']).mean(1)
        rex = R['EX'].mean(1)
        bs = d_[bi].mean(1)
        lo, hi = np.quantile(bs, [0.025, 0.975])
        marg = 0.05 * rex.mean()
        out['T2'][tag] = dict(delta=float(d_.mean()), ci=[float(lo), float(hi)], margin=float(marg),
                              R_EX=float(rex.mean()), pass_=bool(lo >= -marg and hi <= marg))
        rin = R['IND'].mean(1)
        ratio = rex.sum() / rin.sum()
        br = rex[bi].sum(1) / rin[bi].sum(1)
        lo, hi = np.quantile(br, [0.025, 0.975])
        out['T1'][tag] = dict(ratio=float(ratio), ci=[float(lo), float(hi)],
                              pass_=bool(ratio <= 0.8 and hi < 1.0))
    if n in (8, 16):
        pb = [m for m in PBIT if m in R]
        others = [m for m in methods if m not in pb and m not in EXCL]
        Rm = {m: R[m].mean(1) for m in methods}      # per-instance means
        Om = {m: O[m].mean() for m in methods}
        lo_ops = min(Om[m] for m in pb); hi_ops = max(Om[m] for m in pb)
        beats = []
        for q in others:
            c = Om[q]
            if c < lo_ops or c > hi_ops:
                continue
            cand = [m for m in pb if Om[m] <= c]
            # envelope: best p-bit regret at ops <= c, recomputed in each bootstrap sample
            env_pt = min(Rm[m].mean() for m in cand)
            diff_pt = Rm[q].mean() - 0.95 * env_pt
            bs = np.empty(B)
            for b in range(B):
                ii = bi[b]
                env = min(Rm[m][ii].mean() for m in cand)
                bs[b] = Rm[q][ii].mean() - 0.95 * env
            hi = np.quantile(bs, 0.975)
            beats.append(dict(method=q, ops=float(c), R=float(Rm[q].mean()), env=float(env_pt),
                              diff=float(diff_pt), ci_hi=float(hi), beats=bool(hi < 0)))
        out['T3'][tag] = dict(pbit_ops_range=[float(lo_ops), float(hi_ops)], comparisons=beats,
                              pass_=bool(not any(x['beats'] for x in beats)))


def verdict(sec):
    v = [x['pass_'] for x in out[sec].values()]
    return dict(passed=int(sum(v)), total=len(v), pass_=bool(len(v) > 0 and sum(v) * 3 >= 2 * len(v)))


out['verdict'] = {s: verdict(s) for s in ('T2', 'T1', 'T3')}
print(json.dumps(out['verdict'], indent=1))
for s in ('T2', 'T1'):
    for k, v in out[s].items():
        print(s, k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
for k, v in out['T3'].items():
    print('T3', k, v['pass_'], [(x['method'], round(x['R'], 1), round(x['env'], 1), x['beats']) for x in v['comparisons']])
json.dump(out, open(os.path.join(D, 'analysis.json'), 'w'), indent=1)
