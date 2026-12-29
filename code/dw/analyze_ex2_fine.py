"""EX2 stage 1, fine stage: per cue, the (m, s) at the coarse-best h with the smallest objective (geometric mean
over the 6 rho of seed-mean regret of D / seed-mean regret of b*, seeds 2001-2048, b* regret from stage 0).
Freezes the rules D_A..D_D, b*, and the lookup table for the 8 evaluation rho (rho not on the selection grid:
linear interpolation of the best log2 b in log rho, rounded to an integer). Writes results/dw/ex2/frozen.json.
Also reports, per cue, the coarse-stage cells (any h) that were not refined and whose coarse score is within 2% of
the coarse score of the best refined start point (possible misses; descriptive only)."""
import glob, json, os, re, collections
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/dw/ex2')
RHOS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
EVAL_RHOS = [0.001, 0.002, 0.003, 0.01, 0.03, 0.05, 0.1, 0.3]
SEEDS = list(range(2001, 2049))
s0 = json.load(open(R + '/stage0_summary.json')); bstar = s0['bstar_all48']
z = json.load(open(R + '/stage1/std_summary.json')); c = json.load(open(R + '/stage1/coarse_summary.json'))
ref = np.array([[list(json.load(open('%s/stage0/b%d_r%g_i%d.json' % (R, bstar, r, i)))['methods'].values())[0]['Rmean']
                 for i in SEEDS] for r in RHOS]).mean(1)
cells = collections.defaultdict(dict)
for f in glob.glob(R + '/stage1/fine/*.json'):
    cue, h, m, s, r, i = re.search(r'/([ABCD])_h(\d+)_m([-\d.]+)_s([-\d.]+)_r([\d.]+)_i(\d+)\.json$', f).groups()
    cells[(cue, int(h), float(m), float(s))][(float(r), int(i))] = list(json.load(open(f))['methods'].values())[0]['Rmean']
score = {}
for k, d in cells.items():
    if len(d) == len(RHOS) * len(SEEDS):
        mr = np.array([np.mean([d[(r, i)] for i in SEEDS]) for r in RHOS])
        score[k] = float(np.exp(np.mean(np.log(mr / ref))))
print('complete fine cells', len(score), 'of', len(cells))
best = s0['best_b_per_rho_all48']
lb = np.array([np.log2(best[str(r)]) for r in RHOS])
table = {str(r): int(2 ** int(np.floor(np.interp(np.log(r), np.log(RHOS), lb) + 0.5))) for r in EVAL_RHOS}
rules = {}
for cue in 'ABCD':
    ks = [k for k in score if k[0] == cue]
    k = min(ks, key=lambda k: score[k])
    mu, sd = z['%s_h%d' % (cue, k[1])]
    rules['D_' + cue] = dict(DW_CUE=cue, DW_H=k[1], DW_M=k[2], DW_S=k[3], DW_MU=mu, DW_SD=sd, score=score[k],
                             top5=[[kk[2], kk[3], score[kk]] for kk in sorted(ks, key=lambda kk: score[kk])[:5]])
    print(cue, rules['D_' + cue])
miss = {}
for cue in 'ABCD':
    hb = c['best'][cue]['h']; top = c['best'][cue]['top']; ref0 = top[0][2]
    refined = {(hb, t[0], t[1]) for t in top}
    miss[cue] = sorted([[k, v] for k, v in c['scores'].items() if k.startswith(cue + '_')
                        and (int(re.search(r'_h(\d+)', k).group(1)), float(re.search(r'_m([-\d.]+)', k).group(1)),
                             float(re.search(r'_s([-\d.]+)', k).group(1))) not in refined and v <= ref0 * 1.02],
                       key=lambda kv: kv[1])
    print('possible misses', cue, miss[cue])
out = dict(bstar=bstar, possible_misses=miss, table=table, rules=rules, DW_HLONG_CAP=300, DW_WARM=30,
           fine_scores={'%s_h%d_m%g_s%g' % k: v for k, v in sorted(score.items())})
json.dump(out, open(R + '/frozen.json', 'w'), indent=1)
print('table', table)
