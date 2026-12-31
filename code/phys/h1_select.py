"""PLAN H1 v2.4 section 5: report all 18 development combinations and apply the selection rule.
Per seed: mean loss per observation; Delta/G per seed = (L_f - L_exact)/(L_prior - L_exact); median over seeds."""
import json, numpy as np
from collections import defaultdict

R = json.load(open('results/phys/h1_dev_runs.json'))
by = defaultdict(list)
for d in R:
    by[(d['m_obs'], d['q'], d['r_obs'])].append(d)
rows = []
for key in sorted(by):
    ds = by[key]; k = lambda d, f: d[f] / d['nobs']
    g_s = [(k(d, 'prior_s') - k(d, 'exact_s')) / k(d, 'prior_s') for d in ds]
    g_h = [(k(d, 'prior_h') - k(d, 'exact_h')) / np.log(2) for d in ds]
    dg = {}
    for f in ('mf', 'block'):
        for c in ('s', 'h'):
            dg[f + '_' + c] = float(np.median([(k(d, f + '_' + c) - k(d, 'exact_' + c)) / (k(d, 'prior_' + c) - k(d, 'exact_' + c)) for d in ds]))
    g_n = [k(d, 'prior_s') - k(d, 'exact_s') for d in ds]
    row = dict(m_obs=key[0], q=key[1], r_obs=key[2], nseeds=len(ds), G_sensor_nats=float(np.median(g_n)), G_sensor_frac=float(np.median(g_s)), G_hidden_frac_ln2=float(np.median(g_h)), **dg)
    row['informative'] = row['G_sensor_frac'] >= 0.20 and row['G_hidden_frac_ln2'] >= 0.10
    row['cheap_both_fail_sensor'] = dg['mf_s'] > 0.1 and dg['block_s'] > 0.1
    row['cheap_pass_two_score'] = {f: dg[f + '_s'] <= 0.1 and dg[f + '_h'] <= 0.1 for f in ('mf', 'block')}
    rows.append(row)
elig = [r for r in rows if r['informative'] and r['cheap_both_fail_sensor']]
primary = max(elig, key=lambda r: r['G_sensor_nats']) if elig else None   # plan section 5: largest G_sensor (nats)
out = dict(rows=rows, n_informative=sum(r['informative'] for r in rows), n_cheap_both_fail=sum(r['cheap_both_fail_sensor'] for r in rows),
           primary=primary, stop='S0' if primary is None else None)
json.dump(out, open('results/phys/h1_dev_select.json', 'w'), indent=1)
for r in rows:
    print(r['m_obs'], r['q'], r['r_obs'], 'Gs %.2f Gh %.2f | mf %.2f/%.2f block %.2f/%.2f' % (r['G_sensor_frac'], r['G_hidden_frac_ln2'], r['mf_s'], r['mf_h'], r['block_s'], r['block_h']), 'INF' if r['informative'] else '', 'CHEAPFAIL' if r['cheap_both_fail_sensor'] else '')
print('primary', primary and (primary['m_obs'], primary['q'], primary['r_obs']), out['stop'])
