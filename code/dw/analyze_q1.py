"""Q1 analysis (plan v3, fixed before the evaluation run).

usage: python analyze_q1.py CLOSED_DIR REPLAY_DIR out.json
CLOSED_DIR: dw2run outputs (closed loop); REPLAY_DIR: q1replay outputs (history WG16-TS).
Ratios are ratios of instance means, geometric mean over the primary rho set; paired bootstrap
over instances (20000 resamples, 95% percentile interval). Verdicts with a smallest effect of 5%.
"""
import sys, json, glob
import numpy as np

PRIMARY = [0.003, 0.01, 0.03, 0.1]
NBOOT, SEED, DELTA = 20000, 12345, 0.95
KS = [1, 4, 16, 64, 256, 1024]


def load(d, field):
    """{rho: {inst: {method: value}}}"""
    out = {}
    for f in glob.glob(d.rstrip('/') + '/*.json'):
        r = json.load(open(f))
        out.setdefault(r['rho'], {})[r['inst']] = {m: v[field] for m, v in r['methods'].items() if field in v}
    return out


def common(D, methods):
    sets = [set(i for i, v in D[r].items() if all(m in v for m in methods)) for r in PRIMARY]
    return sorted(set.intersection(*sets))


def ratio_boot(D, num, den):
    insts = common(D, [num, den])
    X = {r: (np.array([D[r][i][num] for i in insts]), np.array([D[r][i][den] for i in insts])) for r in PRIMARY}
    def stat(ix):
        return float(np.exp(np.mean([np.log(X[r][0][ix].mean() / X[r][1][ix].mean()) for r in PRIMARY])))
    n = len(insts)
    est = stat(np.arange(n))
    rs = np.random.RandomState(SEED)
    bs = np.array([stat(rs.randint(n, size=n)) for _ in range(NBOOT)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # one-sided p for "ratio < 1" (used only for Holm ordering of B1)
    p = float((np.sum(bs >= 1.0) + 1) / (NBOOT + 1))
    return dict(n=n, ratio=est, lo=float(lo), hi=float(hi), p_one_sided=p,
                per_rho={str(r): float(X[r][0].mean() / X[r][1].mean()) for r in PRIMARY})


def verdict(lo, hi):
    if hi < DELTA:
        return 'supported (>=5% improvement)'
    if lo > 1.0:
        return 'deterioration supported'
    if lo > DELTA:
        return 'rejected (5% improvement excluded)'
    return 'inconclusive'


def slope_boot(D):
    ms = ['WG%d' % k for k in KS]
    insts = common(D, ms)
    x = np.log2(KS)
    # per instance: mean over primary rho of log loss, then OLS slope on log2 k
    Y = np.array([[np.mean([D[r][i][m] for r in PRIMARY]) for m in ms] for i in insts])
    sl = np.array([np.polyfit(x, y, 1)[0] for y in Y])
    rs = np.random.RandomState(SEED)
    bs = np.array([sl[rs.randint(len(sl), size=len(sl))].mean() for _ in range(NBOOT)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=len(insts), slope=float(sl.mean()), lo=float(lo), hi=float(hi), negative=bool(hi < 0),
                curve=[float(v) for v in Y.mean(0)])


def main():
    cdir, rdir, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    R = load(rdir, 'logloss')
    res = {}
    a1 = ratio_boot(R, 'WG1024', 'WG16'); a1['verdict'] = verdict(a1['lo'], a1['hi']); res['A1'] = a1
    res['A2'] = slope_boot(R)
    res['A_desc_vs_FF'] = {('WG%d' % k): ratio_boot(R, 'WG%d' % k, 'FF') for k in KS}
    C = load(cdir, 'Rmean')
    b = {pol: ratio_boot(C, 'WG1024' + suf, 'WG16' + suf) for pol, suf in (('TS', ''), ('greedy', 'g'))}
    # Holm over the two policies on the one-sided p (alpha 0.05)
    order = sorted(b, key=lambda k: b[k]['p_one_sided'])
    for j, pol in enumerate(order):
        b[pol]['holm_alpha'] = 0.05 / (len(order) - j)
        b[pol]['holm_pass'] = bool(b[pol]['p_one_sided'] < b[pol]['holm_alpha'] and all(b[o]['holm_pass'] for o in order[:j]))
        b[pol]['verdict'] = verdict(b[pol]['lo'], b[pol]['hi'])
    res['B1'] = b
    c1 = ratio_boot(C, 'HYmf16', 'WGt16')
    c1['within_equiv'] = bool(c1['lo'] >= DELTA and c1['hi'] <= 1 / DELTA)
    res['C1'] = c1
    res['B_desc'] = {pol: {('WG%d' % k): ratio_boot(C, 'WG%d' % k + suf, 'FF' + suf) for k in KS}
                     for pol, suf in (('TS', ''), ('greedy', 'g'))}
    json.dump(res, open(outp, 'w'), indent=1)
    for key in ('A1',):
        print(key, '%.3f [%.3f, %.3f] n=%d -> %s' % (res[key]['ratio'], res[key]['lo'], res[key]['hi'], res[key]['n'], res[key]['verdict']))
    print('A2 slope %.4f [%.4f, %.4f]' % (res['A2']['slope'], res['A2']['lo'], res['A2']['hi']))
    for pol in ('TS', 'greedy'):
        x = res['B1'][pol]
        print('B1', pol, '%.3f [%.3f, %.3f] n=%d holm=%s -> %s' % (x['ratio'], x['lo'], x['hi'], x['n'], x['holm_pass'], x['verdict']))
    print('C1 %.3f [%.3f, %.3f] within=%s' % (c1['ratio'], c1['lo'], c1['hi'], c1['within_equiv']))


if __name__ == '__main__':
    main()
