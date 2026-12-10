# Aggregate the diag logs: need-weighted model-table regret of the network's actions, split into bins, before/after the change.
import json, glob, os, sys, collections, numpy as np
D = sys.argv[1]; S = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob(os.path.join(D, 'n*_r*', '*', '*.json')):
    try: e = json.load(open(f))
    except Exception: continue
    kind = f.split(os.sep)[-2]; ag = os.path.basename(f)[:-5].split('_', 2)[2]; k0 = e['change']['step']
    for i, l in enumerate(e['log']):
        if 'd_tot' not in l: continue
        ph = 'pre' if i < k0 else ('flag' if l['flag'] else 'post')
        for key in ('d_tot', 'd_out', 'd_unset', 'd_set', 'd_set_wave', 'd_need_out', 'd_by_rule', 'agree', 'ticks'):
            S[(kind, ag, ph)][key].append(l[key])
for kind in ('none', 'block', 'gust', 'drift'):
    print(f'== {kind}')
    for ag in sorted({k[1] for k in S}):
        for ph in ('pre', 'flag', 'post'):
            v = S.get((kind, ag, ph))
            if not v: continue
            t = np.sum(v['d_tot']) or 1e-12
            print(f"  {ag:16s} {ph:4s} n={len(v['d_tot']):4d} regret={np.mean(v['d_tot']):.5f}  out={np.sum(v['d_out'])/t:4.0%} unset={np.sum(v['d_unset'])/t:4.0%} "
                  f"set={np.sum(v['d_set'])/t:4.0%} (wave {np.sum(v['d_set_wave'])/t:4.0%})  need_out={np.mean(v['d_need_out']):.2f} "
                  f"rule_stop={np.mean(v['d_by_rule']):.2f} agree={np.mean(v['agree']):.2f} ticks={np.mean(v['ticks']):.0f}")
