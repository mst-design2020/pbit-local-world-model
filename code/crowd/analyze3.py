import json, glob, numpy as np, collections, sys
root = sys.argv[1]
R = [json.load(open(f)) for f in glob.glob(root + '/c_*.json')]
G = collections.defaultdict(list)
for r in R: G[(r['seed'], r['bt'], r['D'])].append(r)
keys = sorted(G); print('conditions', len(keys), 'runs', len(R))
def m(rs, meth, k): return float(np.mean([r[meth][k] for r in rs]))
q1 = q2 = q4 = 0; ratios = []; rows = []
for k in keys:
    rs = G[k]
    a2k, bk = m(rs, 'A2_exact', 'kl_cf'), m(rs, 'B_exact', 'kl_cf')
    a2m, bm = m(rs, 'A2_exact', 'cf_mean_err'), m(rs, 'B_exact', 'cf_mean_err')
    bpk = m(rs, 'B_pc', 'kl_cf'); bpm = m(rs, 'B_pc', 'cf_mean_err'); a1m = m(rs, 'A1', 'cf_mean_err')
    q1 += bk < a2k; q2 += bm < a2m; q4 += bpm < a1m; ratios.append(bpk / bk)
    rows.append((k, a2k, bk, bpk, m(rs,'A1_in_gibbs','kl_cf'), a2m, bm, bpm, a1m,
                 m(rs,'A2_exact','cf_cov_err'), m(rs,'B_exact','cf_cov_err'), m(rs,'A1','cf_cov_err'),
                 m(rs,'A2_exact','kl_fit'), m(rs,'B_exact','kl_fit'),
                 m(rs,'A2_exact','cap_err_all'), m(rs,'B_exact','cap_err_all'), m(rs,'A1','cap_err_all'),
                 rs[0]['fisher']['rank_A'], rs[0]['fisher']['rank_B'], rs[0]['fisher']['n_free']))
print(f"Q1 kl_cf B<A2: {q1}/24  Q2 cf_mean B<A2: {q2}/24  Q3 median B_pc/B_exact kl_cf: {np.median(ratios):.3f}  Q4 cf_mean B_pc<A1: {q4}/24")
print('seed bt D | kl_cf A2 B Bpc A1g | cfmean A2 B Bpc A1 | cfcov A2 B A1mf | klfit A2 B | cap A2 B A1 | rankA rankB free')
for r in rows:
    print(r[0], ' '.join(f'{v:.3g}' if isinstance(v,float) else str(v) for v in r[1:]))
for bt in (1,4):
    for D in (30,100,300):
        sel=[r for r in rows if r[0][1]==bt and r[0][2]==D]
        print('bt',bt,'D',D,'kl_cf A2/B median', round(float(np.median([r[1]/r[2] for r in sel])),2),
              'cfmean A2/B', round(float(np.median([r[5]/r[6] for r in sel])),2))
T = [json.load(open(f)) for f in glob.glob(root + '/tc_*.json')]
if T:
    print('tc runs', len(T))
    for meth in ('A1_in_gibbs','A2_exact','A2_pc','B_exact','B_pc'):
        print(' ', meth, 'kl_cf med', round(float(np.median([t[meth]['kl_cf'] for t in T])),3),
              'cf_mean med', round(float(np.median([t[meth]['cf_mean_err'] for t in T])),4),
              'kl_fit med', round(float(np.median([t[meth]['kl_fit'] for t in T])),3))
    print('  tc B<A2 kl_cf', sum(t['B_exact']['kl_cf'] < t['A2_exact']['kl_cf'] for t in T), '/', len(T))
