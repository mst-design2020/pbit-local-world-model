import json, glob, numpy as np, collections, sys
root = sys.argv[1]; sp = sys.argv[2] if len(sys.argv) > 2 else '1.0'
R = [json.load(open(f)) for f in glob.glob(f'{root}/c_{sp}_*.json')]
G = collections.defaultdict(list)
for r in R: G[(r['seed'], r['bt'], r['D'])].append(r)
keys = sorted(G); print('prior s', sp, 'conditions', len(keys), 'runs', len(R))
m = lambda rs, a, k: float(np.mean([r[a][k] for r in rs if a in r]))
has_pc = all('B_pc' in r for r in R)
q1 = q2 = q4 = 0; rat = []
print('seed bt D | kl_cf prior A1g A2 B A2lap Blap | cfmean A1 A2 B | cap A2 B')
for k in keys:
    rs = G[k]
    q1 += m(rs,'B_exact','kl_cf') < m(rs,'A2_exact','kl_cf'); q2 += m(rs,'B_exact','cf_mean_err') < m(rs,'A2_exact','cf_mean_err')
    if has_pc:
        rat.append(m(rs,'B_pc','kl_cf') / m(rs,'B_exact','kl_cf')); q4 += m(rs,'B_pc','cf_mean_err') < m(rs,'A1','cf_mean_err')
    print(k, ' '.join(f'{v:.3g}' for v in [m(rs,'prior_only','kl_cf'), m(rs,'A1_in_gibbs','kl_cf'), m(rs,'A2_exact','kl_cf'), m(rs,'B_exact','kl_cf'),
          m(rs,'A2_laplace','kl_cf'), m(rs,'B_laplace','kl_cf'), m(rs,'A1','cf_mean_err'), m(rs,'A2_exact','cf_mean_err'), m(rs,'B_exact','cf_mean_err'),
          m(rs,'A2_exact','cap_err'), m(rs,'B_exact','cap_err')]))
print(f'Q1 {q1}/24  Q2 {q2}/24' + (f'  Q3 {np.median(rat):.3f}  Q4 {q4}/24' if has_pc else ''))
for bt in (1, 4):
    for D in (30, 100, 300):
        sel = [G[k] for k in keys if k[1] == bt and k[2] == D]
        print('bt', bt, 'D', D, 'kl_cf A2/B med', round(float(np.median([m(rs,'A2_exact','kl_cf') / m(rs,'B_exact','kl_cf') for rs in sel])), 2),
              'cfmean A2/B med', round(float(np.median([m(rs,'A2_exact','cf_mean_err') / m(rs,'B_exact','cf_mean_err') for rs in sel])), 2))
print('laplace: B<A2 kl_cf', sum(m(G[k],'B_laplace','kl_cf') < m(G[k],'A2_laplace','kl_cf') for k in keys), '/24',
      '| B_exact<prior_only', sum(m(G[k],'B_exact','kl_cf') < m(G[k],'prior_only','kl_cf') for k in keys), '| A2<prior', sum(m(G[k],'A2_exact','kl_cf') < m(G[k],'prior_only','kl_cf') for k in keys))
T = [json.load(open(f)) for f in glob.glob(f'{root}/tc_*.json')]
if T and sp == '1.0':
    print('tc runs', len(T), 'B<A2 kl_cf', sum(t['B_exact']['kl_cf'] < t['A2_exact']['kl_cf'] for t in T),
          'med kl_cf A2', round(float(np.median([t['A2_exact']['kl_cf'] for t in T])), 3), 'B', round(float(np.median([t['B_exact']['kl_cf'] for t in T])), 3),
          'cfmean B<A2', sum(t['B_exact']['cf_mean_err'] < t['A2_exact']['cf_mean_err'] for t in T))
nc = [f for f in glob.glob(f'{root}/c_{sp}_*.json') if json.load(open(f))['B_exact']['dec'] > 1e-3 or json.load(open(f))['A2_exact']['dec'] > 1e-3]
print('not converged (exact):', len(nc))
