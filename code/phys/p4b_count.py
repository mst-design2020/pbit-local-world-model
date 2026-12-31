"""PLAN P4b v4.6 section 4: counts on the counting seeds 101-124, after the lock and confirmation.
Needs results/phys/p4b_confirm_N{N}.json.  -> results/phys/p4b_counts_N{N}.json
- D1/D2: H1 PF at N re-run with the frozen code (stored sums must be reproduced exactly at N = 128: stop rule);
  attempts per observation from the same random stream (rng.poisson as h1.run_pf draws them).
- H: cell network at the locked r* (4 replicates, filter seeds as H1), per observation: clock events, latch
  changes, sampler transitions (propagation and settle), slots rewritten; accuracy reported descriptively only.
- E: uniformization terms per gap at the selected variant (the term count depends only on Lam x gap and the tolerance).
Usage: python3 code/phys/p4b_count.py [N]"""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__)); import h1, p4b_cells as pc, p4b_accuracy as A

N = int(sys.argv[1]) if len(sys.argv) > 1 else 128
CF = json.load(open(f'results/phys/p4b_confirm_N{N}.json'))
if CF['fallback_required']:
    sys.exit(f'N = {N} not robust on the new seeds (ideal control failed): use the N = 256 fallback (plan section 2)')
RSTAR = float(CF['lock']['r_star']) if CF['H_eligible'] else None
EVAR = CF['E_variant']
STORED = {d['seed']: d for d in json.load(open('results/phys/h1_eval_runs.json'))
          if d['L'] == 4 and d['m_obs'] == 4 and d['q'] == 0.05 and d['r_obs'] == 0.5 and abs(d['beta'] - h1.BETA_C) < 1e-12}


def terms(a, tol, fixed):
    """Number of uniformization terms (k) at Poisson mean a, same stopping rule as h1.Uniformizer.propagate."""
    if a <= 0:
        return 0
    kmax = int(a + 10 * np.sqrt(a) + 30)
    logw = -a; w = np.exp(logw); w = A._fx(w) if fixed else w
    acc = w; k = 0
    while k < kmax and 1 - acc > tol:
        k += 1; logw += np.log(a) - np.log(k); w = np.exp(logw); w = A._fx(w) if fixed else w; acc += w
    return k


def job(seed):
    W = h1.simulate_world(4, A.M, A.Q, A.R, h1.BETA_C, A.T, seed)
    S0 = h1.all_states(W['n']); gaps = np.diff(np.concatenate([[0.0], W['t']]))
    out = dict(seed=seed, nobs=len(gaps), gaps=gaps.tolist(), d1_attempts=[], d1_attempts_max=[], reproduced=None,
               h=[], h_acc=[], h_asym=[], h_2N=[])
    rep_ok = []
    for rep in range(A.REPS):
        fs = seed * 100 + rep
        rng = np.random.default_rng([fs, 1]); att = []
        for g in gaps:
            nv = rng.poisson(W['n'] * h1.K0 * g, size=N); att.append((int(nv.sum()), int(nv.max())))
            rng.integers(2 ** 31 - 1); rng.random()
        out['d1_attempts'].append([a[0] for a in att]); out['d1_attempts_max'].append([a[1] for a in att])
        if N == 128:
            P = h1.run_pf(W, N, fs, S0=S0); st = STORED[seed]['pf']['128'][rep]
            rep_ok.append(bool(P['s'].sum() == st['s'] and P['h'].sum() == st['h']))
        if RSTAR is not None:
            o = pc.run_pf_cells(W, N, fs, RSTAR, mode=1, S0=S0, counters=True)
            out['h'].append(o['per_obs'].tolist()); out['h_acc'].append(dict(s=float(o['s'].sum()), h=float(o['h'].sum())))
            o = pc.run_pf_cells(W, N, fs, RSTAR, mode=1, asym=True, S0=S0, counters=True)      # secondary: 1:2 clock
            out['h_asym'].append(o['per_obs'].tolist())
            o = pc.run_pf_cells(W, 2 * N, fs, RSTAR, mode=1, S0=S0, counters=True)             # secondary: H at 2N
            out['h_2N'].append(o['per_obs'].tolist())
    out['reproduced'] = all(rep_ok) if rep_ok else None
    U = h1.Uniformizer(*h1.generator(S0, W['nb'], W['beta']))
    fixed = EVAR.startswith('32bit'); tol = float(EVAR.split('_')[1])
    out['E_terms'] = [terms(U.Lam * g, tol, fixed) for g in gaps]; out['Lam'] = U.Lam; out['E_variant'] = EVAR
    st = STORED[seed]; out['ref'] = {k: st[k] for k in ('exact_s', 'exact_h', 'prior_s', 'prior_h')}
    return out


if __name__ == '__main__':
    with Pool(4) as pool:
        rows = sorted(pool.map(job, range(101, 125)), key=lambda d: d['seed'])
    json.dump(dict(N=N, r_star=RSTAR, E_variant=EVAR, lock_sha256=CF['lock_sha256'], rows=rows), open(f'results/phys/p4b_counts_N{N}.json', 'w'))
    if N == 128 and not all(r['reproduced'] for r in rows):
        sys.exit('STOP (plan section 10): counts do not reproduce the stored H1 outputs')
    print('counts done; reproduced:', [r['reproduced'] for r in rows].count(True), 'of', len(rows))
