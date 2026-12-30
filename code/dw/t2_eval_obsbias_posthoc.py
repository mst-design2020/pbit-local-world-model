"""POST-HOC (written after the evaluation analysis): the registered descriptive "observation bias as in stage 0",
which the frozen analyze_t2.py did not compute (its docstring says it does; that is a deviation, reported).
Same method as analyze_t2_stage0.py: arms E-b* and E-tab pooled, edges stratified by quartiles of min(q_e, 1-q_e),
next-day log loss minus prior-only log loss on days after the edge was observed / not observed.
Usage: t2_eval_obsbias_posthoc.py 192 2601  -> results/dw/t2/eval_obsbias_posthoc.json"""
import json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'dw', 't2')
N, S0 = int(sys.argv[1]), int(sys.argv[2]); SEEDS = range(S0, S0 + N)
RHOS = [0.001, 0.002, 0.003, 0.01, 0.03, 0.05, 0.1, 0.3]
load = lambda a, r, i: list(json.load(open(os.path.join(ROOT, 'eval', '%s_r%g_i%d.json' % (a, r, i))))['methods'].values())[0]['t2']
qd = np.array(load('Ebs', RHOS[0], S0)['qdiff']); qs = np.quantile(qd, [0.25, 0.5, 0.75]); strat = np.searchsorted(qs, qd, side='right')
ob = {}
for r in RHOS:
    s = np.zeros((2, 4)); n = np.zeros((2, 4)); never = []
    for arm in ('Ebs', 'Etab'):
        for i in SEEDS:
            v = load(arm, r, i); ds = np.array(v['dsum']); dc = np.array(v['dcnt']); no = np.array(v['nobs'])
            never.append(int((no == 0).sum()))
            for g in range(2):
                for k in range(4):
                    m = strat == k; s[g, k] += ds[g, m].sum(); n[g, k] += dc[g, m].sum()
    ob['%g' % r] = dict(never_observed_edges=float(np.mean(never)),
                        observed_minus_prior=[float(x) for x in s[0] / np.maximum(n[0], 1)],
                        unobserved_minus_prior=[float(x) for x in s[1] / np.maximum(n[1], 1)])
out = dict(post_hoc=True, note='registered descriptive omitted by frozen analyze_t2.py; computed afterwards', strata_cuts=[float(x) for x in qs], obs_bias=ob)
json.dump(out, open(os.path.join(ROOT, 'eval_obsbias_posthoc.json'), 'w'), indent=1)
for r, o in ob.items(): print(r, round(o['never_observed_edges'], 1), [round(x, 3) for x in o['observed_minus_prior']], [round(x, 3) for x in o['unobserved_minus_prior']])
