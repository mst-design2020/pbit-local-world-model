"""EX2, descriptive, run after the judgements (plan v10 / OSF fw8h2, 'separate script'):
(1) shift of each rule's cue under D relative to the runs with b fixed at b* that were used for standardisation;
(2) time series of b (oscillation check). Nothing here enters any judgement.
Cue window follows summ_ex2_std.py: days t >= DW_WARM and, for EWMA cues, t >= 5 half-lives.
Reference per rho = stage-1 std runs with the same cue and half-life at the same rho (b fixed at b*).
Writes results/dw/ex2/traces_summary.json."""
import glob, json, os, re, collections
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/dw/ex2')

def window(env):
    w = int(env['DW_WARM'])
    if env['DW_CUE'] != 'B':
        w = max(w, int(round(5 * float(env['DW_H']))))
    return w

ref = collections.defaultdict(list)
for f in glob.glob(R + '/stage1/std/*_h*_r*_i*.json'):
    m = re.search(r'/([ABCD])_h(\d+)_r([0-9.]+)_i', f)
    e = list(json.load(open(f))['methods'].values())[0]['ex2']
    ref[(m.group(1), m.group(2), m.group(3))].extend(e['cue'][window(e['env']):])

cue = collections.defaultdict(list); osc = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
for f in sorted(glob.glob(R + '/eval/D_?_r*_i*.json')):
    arm, rho = re.search(r'/(D_[ABCD])_r([0-9.]+)_i', f).groups()
    e = list(json.load(open(f))['methods'].values())[0]['ex2']; env = e['env']
    mu, sd = float(env['DW_MU']), float(env['DW_SD'])
    c = np.array(e['cue'][window(env):]); cue[(arm, rho, env['DW_CUE'], env['DW_H'], mu, sd)].append(c)
    lb = np.log2(np.array(e['b'][int(env['DW_WARM']):], float)); d = np.diff(lb); nz = d[d != 0]
    o = osc[arm][rho]
    o['frac_days_b_changes'].append(float(np.mean(d != 0)))
    o['mean_abs_dlog2b'].append(float(np.mean(np.abs(d))))
    o['frac_reversals'].append(float(np.mean(np.sign(nz[1:]) != np.sign(nz[:-1]))) if len(nz) > 1 else np.nan)
    o['lag1_autocorr_log2b'].append(float(np.corrcoef(lb[1:], lb[:-1])[0, 1]) if np.std(lb) > 0 else np.nan)

out = {'cue_shift': {}, 'b_oscillation': {}}
for (arm, rho, k, h, mu, sd), cs in sorted(cue.items()):
    zD = (np.concatenate(cs) - mu) / sd
    rr = ref.get((k, h, rho))
    zr = (np.array(rr) - mu) / sd if rr else None
    out['cue_shift'].setdefault(arm, {})[rho] = dict(
        z_mean_under_D=float(zD.mean()), z_sd_under_D=float(zD.std()),
        z_mean_under_bstar=float(zr.mean()) if zr is not None else None,
        z_sd_under_bstar=float(zr.std()) if zr is not None else None, n_runs=len(cs))
for arm, d in osc.items():
    out['b_oscillation'][arm] = {rho: {k: float(np.nanmean(v)) for k, v in o.items()} for rho, o in sorted(d.items())}
json.dump(out, open(R + '/traces_summary.json', 'w'), indent=1)
for arm in sorted(out['cue_shift']):
    print(arm, {r: (round(v['z_mean_under_D'], 2), None if v['z_mean_under_bstar'] is None else round(v['z_mean_under_bstar'], 2)) for r, v in out['cue_shift'][arm].items()})
for arm in sorted(out['b_oscillation']):
    print(arm, {r: (round(v['frac_days_b_changes'], 2), round(v['frac_reversals'], 2), round(v['lag1_autocorr_log2b'], 2)) for r, v in out['b_oscillation'][arm].items()})
