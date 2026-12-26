"""TS4 judgement (PLAN_TS4_粗いギブス_1226.md). Per-instance log ratios, 95% t intervals.
V1 (main, 16x16 J1.2 mid): G1 / PCFTP upper < 1.05 (non-inferior to exact posterior sampling).
V2 (main, same condition): G1 vs the best non-Gibbs approximation with ops <= ops(G16) (SW, SMC, MF, IND), chosen on
    the selection half (odd/even instance), evaluated on the other half; both directions upper < 0.95.
V3 (each secondary condition: 16x16 J1.0 mid, J1.2 lo, J1.2 hi): G1 / PCFTP upper < 1.05, reported per condition.
GQ (variable-budget event-driven Gibbs) is descriptive."""
import json, glob, os, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_ts2 import tint
D = sys.argv[1]
data = collections.defaultdict(dict)
for f in sorted(glob.glob(os.path.join(D, 'n*_J*_i*.json'))):
    d = json.load(open(f)); reps = list(d['reps'].values())
    data['%dx%d_%s_J%g' % (d['n'], d['n'], d['snr'], d['J'])].setdefault(d['inst'], {}).update({
        m: (np.mean([r[m]['R'] for r in reps]), np.mean([r[m]['ops_total'] for r in reps]) / d['T']) for m in reps[0] if m != 'OR'})
OTH = lambda m: m.startswith('SW') or m.startswith('SMC') or m in ('MF', 'IND')   # MFG (greedy, added later) is not a TS sampler: descriptive only
out = {}
for cond, insts in sorted(data.items()):
    I = sorted(insts); ms = [m for m in insts[I[0]] if all(m in insts[i] for i in I)]
    lR = {m: np.log([insts[i][m][0] for i in I]) for m in ms}; op = {m: np.array([insts[i][m][1] for i in I]) for m in ms}
    r = {}
    m_, l_, u_ = tint(lR['G1'] - lR['PCFTP'], 0.95)
    r['G1_vs_PCFTP'] = dict(ratio=float(np.exp(m_)), ci=[float(np.exp(l_)), float(np.exp(u_))], noninf=bool(np.exp(u_) < 1.05))
    m_, l_, u_ = tint(lR['GQ'] - lR['PCFTP'], 0.95)
    r['GQ_vs_PCFTP_desc'] = dict(ratio=float(np.exp(m_)), ci=[float(np.exp(l_)), float(np.exp(u_))])
    m_, l_, u_ = tint(lR['GQ'] - lR['G1'], 0.95)
    r['GQ_vs_G1_desc'] = dict(ratio=float(np.exp(m_)), ci=[float(np.exp(l_)), float(np.exp(u_))])
    dirs = []
    for sp in (1, 0):
        S = np.array([i % 2 == sp for i in I]); Ev = ~S
        cand = [m for m in ms if OTH(m) and op[m][S].mean() <= op['G16'][S].mean()]
        comp = min(cand, key=lambda m: lR[m][S].mean())
        m_, l_, u_ = tint(lR['G1'][Ev] - lR[comp][Ev], 0.95)
        dirs.append(dict(sel=sp, comp=comp, ratio=float(np.exp(m_)), ci=[float(np.exp(l_)), float(np.exp(u_))], win=bool(np.exp(u_) < 0.95)))
    r['G1_vs_cheap_other'] = dirs
    r['n_inst'] = len(I)
    r['table'] = {m: dict(geoR=float(np.exp(lR[m].mean())), ops_day=float(op[m].mean())) for m in ms}
    out[cond] = r
    print(cond, len(I), 'V1/V3', r['G1_vs_PCFTP'], '\n   V2', dirs, '\n   GQ', r['GQ_vs_PCFTP_desc'], r['GQ_vs_G1_desc'])
    print('   ', ' '.join('%s:%.0f/%.1e' % (m, v['geoR'], v['ops_day']) for m, v in sorted(r['table'].items(), key=lambda kv: kv[1]['ops_day'])))
pc = '16x16_mid_J1.2'
if pc in out:
    out['V1'] = out[pc]['G1_vs_PCFTP']['noninf']; out['V2'] = all(d_['win'] for d_ in out[pc]['G1_vs_cheap_other'])
    print('V1', out['V1'], 'V2', out['V2'])
json.dump(out, open(os.path.join(D, 'analysis_ts4.json'), 'w'), indent=1)
