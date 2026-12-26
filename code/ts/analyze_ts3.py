"""TS3 judgement (PLAN_TS3_確認_1226.md): G16 vs the best other approximation with ops <= ops(G16), chosen on the
selection half (odd/even instances), evaluated on the other half; t interval of per-instance log ratios (95%)."""
import json, glob, os, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_ts2 import tint
D = sys.argv[1]
data = collections.defaultdict(dict)
for f in sorted(glob.glob(os.path.join(D, 'n*_mid_J*_i*.json'))):
    d = json.load(open(f)); reps = list(d['reps'].values())
    data['%dx%d_J%g' % (d['n'], d['n'], d['J'])][d['inst']] = {m: (np.mean([r[m]['R'] for r in reps]), np.mean([r[m]['ops_total'] for r in reps]) / d['T']) for m in reps[0] if m != 'OR'}
OTH = lambda m: m.startswith('SW') or m.startswith('SMC') or m in ('MF', 'PM', 'ENS8', 'IND', 'HIND')
out = {}
for cond, insts in sorted(data.items()):
    I = sorted(insts); ms = [m for m in insts[I[0]] if all(m in insts[i] for i in I)]
    lR = {m: np.log([insts[i][m][0] for i in I]) for m in ms}; op = {m: np.array([insts[i][m][1] for i in I]) for m in ms}
    dirs = []
    for sp in (1, 0):
        S = np.array([i % 2 == sp for i in I]); Ev = ~S
        cand = [m for m in ms if OTH(m) and op[m][S].mean() <= op['G16'][S].mean()]
        comp = min(cand, key=lambda m: lR[m][S].mean())
        m_, l_, u_ = tint(lR['G16'][Ev] - lR[comp][Ev], 0.95)
        dirs.append(dict(sel=sp, comp=comp, ratio=float(np.exp(m_)), ci=[float(np.exp(l_)), float(np.exp(u_))], win=bool(np.exp(u_) < 0.95)))
    table = {m: dict(geoR=float(np.exp(lR[m].mean())), ops_day=float(op[m].mean())) for m in ms}
    out[cond] = dict(n_inst=len(I), dirs=dirs, pass_=all(d_['win'] for d_ in dirs), table=table)
    print(cond, len(I), out[cond]['pass_'], dirs)
    print('   ', ' '.join('%s:%.0f/%.1e' % (m, v['geoR'], v['ops_day']) for m, v in sorted(table.items(), key=lambda kv: kv[1]['ops_day'])))
json.dump(out, open(os.path.join(D, 'analysis_ts3.json'), 'w'), indent=1)
