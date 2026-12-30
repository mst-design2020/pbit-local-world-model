"""EX2 stage 1: frozen standardisation of each cue = mean and SD of its daily values on days t >= DW_WARM (and, for
the EWMA cues A, C, D, t >= 5 half-lives, so that the EWMA start value used in these runs has decayed to about 3%),
pooled over all rho and seeds, from the runs with b fixed at b*. Writes results/dw/ex2/stage1/std_summary.json."""
import glob, json, os, re, collections
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/dw/ex2/stage1')
vals = collections.defaultdict(list); n = collections.Counter()
for f in glob.glob(D + '/std/*_h*_r*_i*.json'):
    key = re.search(r'/([ABCD]_h\d+)_r', f).group(1)
    r = list(json.load(open(f))['methods'].values())[0]['ex2']
    w = int(r['env']['DW_WARM'])
    if r['env']['DW_CUE'] != 'B':
        w = max(w, int(round(5 * float(r['env']['DW_H']))))
    vals[key].extend(r['cue'][w:]); n[key] += 1
out = {k: [float(np.mean(v)), float(np.std(v))] for k, v in sorted(vals.items())}
json.dump(out, open(D + '/std_summary.json', 'w'), indent=1)
for k in out: print(k, n[k], out[k])
