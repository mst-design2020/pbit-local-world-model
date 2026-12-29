"""EX2 stage 1, coarse grid: objective = geometric mean over the 6 rho of (seed-mean regret of D) / (seed-mean
regret of b*), on the seeds of the coarse grid (2001-2024). b* regret comes from stage 0 (b = bstar, same seeds).
Reports, per cue, the best h and the top 10 (m, s) at that h (the plan fixes h at the coarse best for the fine
stage), and all scores. Writes results/dw/ex2/stage1/coarse_summary.json."""
import glob, json, os, re, collections, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/dw/ex2')
RHOS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
SEEDS = list(range(2001, 2025))
TOP = int(sys.argv[1]) if len(sys.argv) > 1 else 10
bstar = json.load(open(R + '/stage0_summary.json'))['bstar_all48']
ref = np.array([[list(json.load(open('%s/stage0/b%d_r%g_i%d.json' % (R, bstar, r, i)))['methods'].values())[0]['Rmean']
                 for i in SEEDS] for r in RHOS]).mean(1)
cells = collections.defaultdict(dict)
for f in glob.glob(R + '/stage1/coarse/*.json'):
    cue, h, m, s, r, i = re.search(r'/([ABCD])_h(\d+)_m(-?\d+)_s(-?\d+)_r([\d.]+)_i(\d+)\.json$', f).groups()
    cells[(cue, int(h), int(m), int(s))][(float(r), int(i))] = list(json.load(open(f))['methods'].values())[0]['Rmean']
score = {}
for key, d in cells.items():
    if len(d) != len(RHOS) * len(SEEDS):
        continue
    mr = np.array([np.mean([d[(r, i)] for i in SEEDS]) for r in RHOS])
    score[key] = float(np.exp(np.mean(np.log(mr / ref))))
nexp = 4 * 0 + (3 * 3 + 1) * 30
print('complete cells', len(score), 'of', nexp)
out = dict(bstar=bstar, scores={'%s_h%d_m%d_s%d' % k: v for k, v in sorted(score.items())}, best={})
for cue in 'ABCD':
    ks = [k for k in score if k[0] == cue]
    if not ks:
        continue
    hbest = min(ks, key=lambda k: score[k])[1]
    top = sorted([k for k in ks if k[1] == hbest], key=lambda k: score[k])[:TOP]
    out['best'][cue] = dict(h=hbest, top=[[k[2], k[3], score[k]] for k in top],
                            s0=[score[k] for k in ks if k[1] == hbest and k[3] == 0])
    print(cue, 'h', hbest, [(k[2], k[3], round(score[k], 4)) for k in top[:5]])
json.dump(out, open(R + '/stage1/coarse_summary.json', 'w'), indent=1)
