"""PLAN H1 v2.4 section 4 analysis (run once on the evaluation results).
Per world seed: mean loss per observation (PF: averaged over the 4 replicates first); Delta/G per seed for sensors
and hidden sites; median over seeds; pass = both medians <= 0.1 (point estimate); bootstrap 95% CI over seeds
(10,000 resamples, seed 20261231) and the fraction of seeds <= 0.1."""
import json, numpy as np
from collections import defaultdict

E_GATE = 0.1; NS = [16, 32, 64, 128, 256, 512, 1024]
R = json.load(open('results/phys/h1_eval_runs.json')); SEL = json.load(open('results/phys/h1_dev_select.json'))
rng = np.random.default_rng(20261231)


def ratio(d, f, c):
    k = lambda x: x / d['nobs']
    return (k(d[f + '_' + c]) - k(d['exact_' + c])) / (k(d['prior_' + c]) - k(d['exact_' + c]))


def summary(vals):
    v = np.array(vals); med = float(np.median(v))
    bs = np.median(v[rng.integers(0, len(v), (10000, len(v)))], axis=1)
    return dict(median=med, ci=[float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], frac_le=float(np.mean(v <= E_GATE)))


by = defaultdict(list)
for d in R:
    by[(d['L'], round(d['beta'], 6), d['m_obs'], d['q'], d['r_obs'])].append(d)
out = {}
for key, ds in sorted(by.items()):
    ent = {}
    for f in ('mf', 'block'):
        ent[f] = {c: summary([ratio(d, f, c) for d in ds]) for c in ('s', 'h')}
        ent[f]['pass'] = ent[f]['s']['median'] <= E_GATE and ent[f]['h']['median'] <= E_GATE
        ent[f]['rmse_hidden'] = float(np.median([d['rmse_' + f] / d['nobs'] for d in ds]))
        if 'far_exact' in ds[0]:
            ent[f]['far_dg'] = summary([(d['far_' + f] - d['far_exact']) / (d['far_prior'] - d['far_exact']) for d in ds])
    ent['pf'] = {}
    for N in NS:
        e = {}
        for c in ('s', 'h'):
            vals = []
            for d in ds:
                Lf = np.mean([r[c] for r in d['pf'][str(N)]]) / d['nobs']
                ex = d['exact_' + c] / d['nobs']; pr = d['prior_' + c] / d['nobs']
                vals.append((Lf - ex) / (pr - ex))
            e[c] = summary(vals)
        e['pass'] = e['s']['median'] <= E_GATE and e['h']['median'] <= E_GATE
        e['ess_med'] = float(np.median([r['ess_med'] for d in ds for r in d['pf'][str(N)]]))
        e['ess_p05'] = float(np.median([r['ess_p05'] for d in ds for r in d['pf'][str(N)]]))
        e['clip_cost_nats_per_obs'] = float(np.mean([r['clip_cost'] / d['nobs'] for d in ds for r in d['pf'][str(N)]]))
        e['rmse_hidden'] = float(np.median([np.mean([r['rmse'] for r in d['pf'][str(N)]]) / d['nobs'] for d in ds]))
        if 'far_exact' in ds[0]:
            e['far_dg'] = summary([(np.mean([r['far'] for r in d['pf'][str(N)]]) - d['far_exact']) / (d['far_prior'] - d['far_exact']) for d in ds])
        e['clip_sites_per_obs'] = float(np.mean([r['clip_sites'] / d['nobs'] for d in ds for r in d['pf'][str(N)]]))
        ent['pf'][N] = e
    passing = [N for N in NS if ent['pf'][N]['pass']]
    ent['smallest_passing_N'] = passing[0] if passing else None
    ent['nseeds'] = len(ds)
    out['|'.join(map(str, key))] = ent
p = SEL['primary']; pk = '|'.join(map(str, (4, round(0.5 * np.log(1 + np.sqrt(2)), 6), p['m_obs'], p['q'], p['r_obs'])))
P = out[pk]
cheap_pass = P['mf']['pass'] or P['block']['pass']
pf_pass = P['smallest_passing_N'] is not None and P['smallest_passing_N'] <= 256
reading = '(b) / S0b: a cheap filter passes on the primary combination (too easy at this size)' if cheap_pass else (
    '(a) PF passes with N <= 256 and both cheap filters fail: go to P4b' if pf_pass else '(c) / S1: no N <= 256 passes')
# Sensitivity (OSF disclosure): the primary under the fraction-of-prior-loss reading of 'largest G_sensor'.
SK = '|'.join(map(str, (4, round(0.5 * np.log(1 + np.sqrt(2)), 6), 2, 0.05, 0.5)))
res = dict(primary=pk, reading=reading, sensitivity_fraction_reading=dict(key=SK, mf_pass=out[SK]['mf']['pass'], block_pass=out[SK]['block']['pass'], smallest_passing_N=out[SK]['smallest_passing_N']), results=out,
           s0b_count_L4=sum(1 for k, v in out.items() if k.startswith('4|' + str(round(0.5 * np.log(1 + np.sqrt(2)), 6))) and (v['mf']['pass'] or v['block']['pass'])))
json.dump(res, open('results/phys/h1_eval_summary.json', 'w'), indent=1, default=str)
print(reading); print('primary', pk, 'smallest N', P['smallest_passing_N'], 'mf', P['mf']['s']['median'], P['mf']['h']['median'], 'block', P['block']['s']['median'], P['block']['h']['median'])
