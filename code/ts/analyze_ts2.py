"""Judgement of TS2 (PLAN_TS2.md v3, section 7). usage: python analyze_ts2.py RESULT_DIR
Files: RESULT_DIR/n{n}_mid_J{J}_i{inst}.json (ts2run.py output). Writes RESULT_DIR/analysis_ts2.json."""
import json, glob, os, sys, collections
import numpy as np
from scipy import stats

D = sys.argv[1]
PBIT = ['PCFTP'] + ['G%d' % k for k in (1, 2, 4, 8, 16, 32, 64)]
GK = PBIT[1:]


def is_other(m):
    return (m.startswith('SW') or m.startswith('SMC') or m.startswith('ENS') or m in ('PM', 'MF', 'IND', 'HIND'))


def load():
    data = collections.defaultdict(dict)      # cond -> inst -> {m: (meanR, mean ops/day, opsvec/day)}
    meta = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(D, 'n*_mid_J*_i*.json'))):
        d = json.load(open(f))
        cond = '%dx%d_J%g' % (d['n'], d['n'], d['J'])
        reps = list(d['reps'].values())
        ms = reps[0].keys()
        data[cond].setdefault(d['inst'], {}).update({m: (float(np.mean([r[m]['R'] for r in reps])),
                                     float(np.mean([r[m]['ops_total'] for r in reps])) / d['T'],
                                     np.mean([r[m]['ops'] for r in reps], 0) / d['T']) for m in ms})
        meta[cond][d['inst']] = d['xtrue_mean']
    return data, meta


def tint(v, level):
    v = np.asarray(v); n = len(v); m = v.mean(); se = v.std(ddof=1) / np.sqrt(n)
    q = stats.t.ppf(1 - (1 - level) / 2, n - 1)
    return m, m - q * se, m + q * se


def front(points):
    """points: list of (ops, logR, name) -> Pareto front sorted by ops (running minimum of logR)."""
    pts = sorted(points)
    fr = []
    for o, l, nm in pts:
        if not fr or l < fr[-1][1]:
            fr.append((o, l, nm))
    return fr


def env_weights(fr, b):
    """Which front points (and log-ops weights) give the envelope value at budget b (no extrapolation)."""
    if b <= fr[0][0]:
        return [(fr[0][2], 1.0)]
    for (o1, l1, n1), (o2, l2, n2) in zip(fr[:-1], fr[1:]):
        if o1 <= b <= o2:
            w = (np.log(b) - np.log(o1)) / (np.log(o2) - np.log(o1))
            return [(n1, 1 - w), (n2, w)]
    return [(fr[-1][2], 1.0)]


def analyse(data, meta, weights=None, wpbit=1.0):
    """weights: per-op-type weights (len 5) for the sensitivity analysis; wpbit scales p-bit methods' ops."""
    out = {'U1': {}, 'U2': {}, 'U3': {}, 'table': {}, 'variance_effect': {}}

    def ops_of(rec, m):
        o = rec[1] if weights is None else float(np.dot(rec[2], weights))
        return o * (wpbit if (m in PBIT or m == 'PSAND') else 1.0)

    for cond, insts in sorted(data.items()):
        I = sorted(insts)
        allm = set().union(*[set(insts[i]) for i in I])
        ms = [m for m in sorted(allm) if all(m in insts[i] for i in I)]
        if 'EX' in allm:   # EX was run on a subset of instances (U1 at 8x8 uses that subset)
            IE = [i for i in I if 'EX' in insts[i]]
            lE = lambda m: np.array([np.log(insts[i][m][0]) for i in IE])
            rE = tint(lE('EX') - lE('IND'), 0.95); rEH = tint(lE('EX') - lE('HIND'), 0.95)
        logR = {m: np.array([np.log(insts[i][m][0]) for i in I]) for m in ms}
        ops = {m: np.array([ops_of(insts[i][m], m) for i in I]) for m in ms}
        out['table'][cond] = {m: dict(geoR=float(np.exp(logR[m].mean())), ops_day=float(ops[m].mean())) for m in ms}
        exact = 'EX' if 'EX' in allm else 'PCFTP'
        # U1
        if exact == 'EX':
            r_ind, r_hind = rE, rEH
        else:
            r_ind = tint(logR[exact] - logR['IND'], 0.95); r_hind = tint(logR[exact] - logR['HIND'], 0.95)
        fr_ = np.array([meta[cond][i] for i in I]); med = np.median(fr_)
        strata = {}
        for nm, sel in (('low', fr_ <= med), ('high', fr_ > med)):
            v = (logR['PCFTP'] - logR['IND'])[sel]
            strata[nm] = float(np.exp(v.mean())) if len(v) else None
        out['U1'][cond] = dict(exact=exact, ratio_IND=float(np.exp(r_ind[0])), ci_IND=[float(np.exp(r_ind[1])), float(np.exp(r_ind[2]))],
                               ratio_HIND=float(np.exp(r_hind[0])), ci_HIND=[float(np.exp(r_hind[1])), float(np.exp(r_hind[2]))],
                               pass_=bool(np.exp(r_ind[0]) <= 0.8 and np.exp(r_ind[2]) < 1 and np.exp(r_hind[2]) < 1),
                               by_congestion_IND=strata)
        # variance effect: approximate methods significantly better than exact TS
        ve = {}
        for m in ms:
            if is_other(m) or m in PBIT or m == 'PSAND':
                if m == 'PCFTP':
                    continue
                t_ = tint(logR[m] - logR['PCFTP'], 0.95)
                if np.exp(t_[2]) < 1:
                    ve[m] = float(np.exp(t_[0]))
        out['variance_effect'][cond] = ve
        # selection / evaluation split by instance parity
        u2dirs, u3dirs = [], {'PCFTP': [], 'Gk*': []}
        detail2, detail3 = [], []
        for sel_par in (1, 0):
            S = np.array([i % 2 == sel_par for i in I]); Ev = ~S
            sR = {m: logR[m][S].mean() for m in ms}; sO = {m: ops[m][S].mean() for m in ms}
            kstar = min(GK, key=lambda m: (sR[m], sO[m]))
            pfront = front([(sO[m], sR[m], m) for m in PBIT if m in ms])
            others = [m for m in ms if is_other(m)]

            def best_other(b):
                c = [m for m in others if sO[m] <= b]
                return min(c, key=lambda m: sR[m]) if c else None
            budgets = [('G1', sO['G1']), ('Gk*=' + kstar, sO[kstar]), ('PCFTP', sO['PCFTP'])]
            for m in others:
                if sO[m] < sO['G1'] and sR[m] < sR['G1']:
                    budgets.append(('cheap:' + m, sO[m]))
            level = 1 - 0.05 / len(budgets)
            ok2 = True
            for bn, b in budgets:
                comp = best_other(b)
                if comp is None:
                    detail2.append(dict(sel=sel_par, budget=bn, comp=None)); continue
                ew = env_weights(pfront, b)
                envlog = sum(w * logR[m][Ev] for m, w in ew)
                t_ = tint(envlog - logR[comp][Ev], level)
                p = bool(np.exp(t_[2]) < 1.05)
                ok2 &= p
                detail2.append(dict(sel=sel_par, budget=bn, ops=float(b), envelope=[(m, float(w)) for m, w in ew], comp=comp,
                                    ratio=float(np.exp(t_[0])), upper=float(np.exp(t_[2])), level=level, noninferior=p))
            u2dirs.append(ok2)
            for main, key in (('PCFTP', 'PCFTP'), (kstar, 'Gk*')):
                comp = best_other(sO[main])
                if comp is None:
                    u3dirs[key].append(False); detail3.append(dict(sel=sel_par, method=main, comp=None)); continue
                t_ = tint(logR[main][Ev] - logR[comp][Ev], 0.975)
                p = bool(np.exp(t_[2]) < 0.95)
                u3dirs[key].append(p)
                detail3.append(dict(sel=sel_par, method=main, comp=comp, ratio=float(np.exp(t_[0])), upper=float(np.exp(t_[2])), win=p))
        out['U2'][cond] = dict(pass_=bool(all(u2dirs)), detail=detail2)
        out['U3'][cond] = dict(pass_PCFTP=bool(all(u3dirs['PCFTP'])), pass_Gk=bool(all(u3dirs['Gk*'])), detail=detail3)
    nc = len(out['U1'])
    out['summary'] = dict(
        U1=dict(passed=sum(v['pass_'] for v in out['U1'].values()), total=nc),
        U2=dict(passed=sum(v['pass_'] for v in out['U2'].values()), total=nc),
        U3_PCFTP=dict(passed=sum(v['pass_PCFTP'] for v in out['U3'].values()), total=nc),
        U3_Gk=dict(passed=sum(v['pass_Gk'] for v in out['U3'].values()), total=nc))
    for k in out['summary']:
        out['summary'][k]['pass_'] = out['summary'][k]['passed'] >= 0.75 * nc
    return out


if __name__ == '__main__':
    data, meta = load()
    res = analyse(data, meta)
    sens = {}
    for nm, w, wp in (('pbit_x0.1', None, 0.1), ('pbit_x0.01', None, 0.01),
                      ('rand_exp_x5', [1, 5, 1, 5, 1], 1.0), ('rand_exp_x10', [1, 10, 1, 10, 1], 1.0),
                      ('no_memory', [1, 1, 1, 1, 0], 1.0)):
        r = analyse(data, meta, weights=w, wpbit=wp)
        sens[nm] = r['summary']
    res['sensitivity'] = sens
    json.dump(res, open(os.path.join(D, 'analysis_ts2.json'), 'w'), indent=1)
    print(json.dumps(res['summary'], indent=1))
    for c, v in res['U1'].items():
        print('U1', c, {k: v[k] for k in ('ratio_IND', 'ci_IND', 'ratio_HIND', 'ci_HIND', 'pass_')})
    for c, v in res['U2'].items():
        print('U2', c, v['pass_'], [(d['budget'], d.get('comp'), round(d.get('ratio', 0), 3), round(d.get('upper', 0), 3)) for d in v['detail']])
    for c, v in res['U3'].items():
        print('U3', c, v['pass_PCFTP'], v['pass_Gk'], [(d['method'], d.get('comp'), round(d.get('ratio', 0), 3), round(d.get('upper', 0), 3)) for d in v['detail']])
    print('sensitivity', json.dumps(sens))
