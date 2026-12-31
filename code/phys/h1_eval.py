"""PLAN H1 v2.4 evaluation: world seeds 101-124, 4 filter replicates, N grid, all 18 combinations (primary first),
L = 4 at beta_c; secondaries: L = 3 (all combinations) and beta = 0.3 (primary, L = 4).
Usage: python3 code/phys/h1_eval.py  -> results/phys/h1_eval_runs.json (resumable)."""
import sys, os, json, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__)); import h1

T = 2000.0
GRID = list(itertools.product([2, 4], [0.05, 0.1, 0.2], [0.5, 1.0, 2.0]))
SEEDS = range(101, 125); REPS = 4; NS = [16, 32, 64, 128, 256, 512, 1024]
OUT = 'results/phys/h1_eval_runs.json'
SEL = json.load(open('results/phys/h1_dev_select.json'))


def job(arg):
    L, beta, (m, q, r), seed = arg
    W = h1.simulate_world(L, m, q, r, beta, T, seed)
    E = h1.run_exact(W); M = h1.run_meanfield_fast(W); B = h1.run_block_fast(W)
    hid = h1.hidden_sites(W); Lg = W['L']; sens = W['sens']
    dist = lambda a, b: min(abs(a // Lg - b // Lg), Lg - abs(a // Lg - b // Lg)) + min(abs(a % Lg - b % Lg), Lg - abs(a % Lg - b % Lg))
    far = np.array([i for i in hid if min(dist(i, s) for s in sens) >= 2], np.int64)   # plan section 4 (L = 4)
    farpos = np.array([list(hid).index(i) for i in far], np.int64)
    truth_h = W['truth'][:, hid] > 0; truth_f = W['truth'][:, far] > 0 if len(far) else None
    ll = lambda m, t: float(np.sum(np.mean(-np.log(np.clip(np.where(t, m, 1 - m), 1e-300, None)), axis=1)))
    ex_h = E['marg'][:, hid]
    extra = dict(nfar=int(len(far)), rmse_mf=float(np.sum(np.sqrt(np.mean((M['marg'][:, hid] - ex_h) ** 2, 1)))),
                 rmse_block=float(np.sum(np.sqrt(np.mean((B['marg'][:, hid] - ex_h) ** 2, 1)))))
    if len(far):
        extra.update(far_exact=ll(E['marg'][:, far], truth_f), far_mf=ll(M['marg'][:, far], truth_f), far_block=ll(B['marg'][:, far], truth_f),
                     far_prior=float(len(W['t']) * np.log(2)))
    res = dict(L=L, beta=beta, m_obs=m, q=q, r_obs=r, seed=seed, nobs=len(W['t']),
               exact_s=E['exact_s'].sum(), exact_h=E['exact_h'].sum(), prior_s=E['prior_s'].sum(), prior_h=E['prior_h'].sum(),
               mf_s=M['s'].sum(), mf_h=M['h'].sum(), block_s=B['s'].sum(), block_h=B['h'].sum(), pf={}, **extra)
    S0 = h1.all_states(W['n'])
    for N in NS:
        reps = []
        for rep in range(REPS):
            P = h1.run_pf(W, N, seed * 100 + rep, S0=S0)
            r_ = dict(s=P['s'].sum(), h=P['h'].sum(), ess_med=float(np.median(P['ess'])), ess_p05=float(np.quantile(P['ess'], 0.05)),
                      clip_sites=int(P['clip'].sum()), clip_cost=float(P['clip_cost'].sum()),
                      rmse=float(np.sum(np.sqrt(np.mean((P['marg_h'] - ex_h) ** 2, 1)))))
            if len(far):
                r_['far'] = ll(P['marg_h'][:, farpos], truth_f)
            reps.append(r_)
        res['pf'][str(N)] = reps
    return res


if __name__ == '__main__':
    if SEL['primary'] is None:
        sys.exit('S0 on development seeds: the study stops here (plan section 6); no evaluation run.')
    p = SEL['primary']; prim = (p['m_obs'], p['q'], p['r_obs'])
    order = [prim] + [g for g in GRID if g != prim]
    jobs = [(4, h1.BETA_C, g, s) for g in order for s in SEEDS]
    jobs += [(4, 0.3, prim, s) for s in SEEDS] + [(3, h1.BETA_C, g, s) for g in order for s in SEEDS]
    # Sharding across machines (does not change any result: every job has its own fixed seeds).
    # H1_SHARD=k H1_NSHARD=n: the primary block (first 24 jobs) goes to shard 0; job i (i >= 24) to shard (i - 24) % n.
    K = int(os.environ.get('H1_SHARD', 0)); NSH = int(os.environ.get('H1_NSHARD', 1))
    jobs = [j for i, j in enumerate(jobs) if (K == 0 if i < len(SEEDS) else (i - len(SEEDS)) % NSH == K)]
    out = OUT if K == 0 else OUT.replace('.json', f'_shard{K}.json')
    if os.environ.get('H1_REVERSE'):   # a second machine works the same shard from its end; the merge checks overlaps agree
        jobs = jobs[::-1]; out = OUT.replace('.json', f'_shard{K}r.json')
    done = json.load(open(out)) if os.path.exists(out) else []
    key = lambda d: (d['L'], round(d['beta'], 6), d['m_obs'], d['q'], d['r_obs'], d['seed'])
    have = {key(d) for d in done}
    todo = [j for j in jobs if (j[0], round(j[1], 6), *j[2], j[3]) not in have]
    with Pool(4) as pool:
        for res in pool.imap(job, todo):
            done.append(res); json.dump(done, open(out, 'w'))
            print(len(done), key(res), flush=True)
