"""PLAN P4b v4.6 section 2-3 accuracy runs.  One job = one world seed (H1 primary parameters, T = 2000, L = 4, beta_c).
Per world: frozen H1 exact filter (float64, 1e-13) and prior as references; then
  ideal control (cells with tau_c -> 0), cells at tau/tau_c in {1, 3, 10, 30, 100}   (N = 128, 4 replicates)
  D1 fixed-point random-site PF at 12 / 16 bits and float32                          (N = 128, 4 replicates)
  E: uniformization in emulated 32-bit fixed point at tolerances 1e-2 ... 1e-10, 1e-13 (deterministic)
Filter replicate seeds: seed * 100 + rep, as in H1.  Results are per-seed sums over observations.
Usage:  python3 code/phys/p4b_accuracy.py codecheck        (seeds 101-124, ideal control only)
        python3 code/phys/p4b_accuracy.py select [N]       (seeds 201-248, everything; N default 128)
Resumable; Pool(4) with OMP_NUM_THREADS=1."""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from multiprocessing import Pool
from numba import njit
sys.path.insert(0, os.path.dirname(__file__)); import h1, p4b_cells as pc

T = 2000.0; M, Q, R = 4, 0.05, 0.5; REPS = 4
RATIOS = [1, 3, 10, 30, 100]
RUNGS = [12, 16, 32]            # 32 = float32
TOLS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-13]
FX = 2.0 ** -32                 # 32-bit fixed point, all values in [0, 1]


# ---------------------------------------------------------------- D1: H1 random-site clock in fixed point
@njit(cache=True)
def _d1_propagate(P, nb, thr, bits, nev, seedbase):
    """thr[j] = acceptance threshold for dE = -8, -4, 0, 4, 8 (index (dE + 8) / 4), as integers on a 2^bits grid
    (bits = 32 means float32 thresholds compared with float32 uniforms)."""
    np.random.seed(seedbase)
    n = P.shape[1]; S = 2.0 ** bits
    for a in range(P.shape[0]):
        for e in range(nev[a]):
            i = int(np.random.random() * n)                    # 4-bit site index (exact for n = 16)
            loc = P[a, nb[i, 0]] + P[a, nb[i, 1]] + P[a, nb[i, 2]] + P[a, nb[i, 3]]
            j = (2 * P[a, i] * loc + 8) // 4
            if bits == 32:
                u = np.float32(np.random.random())
                if u < np.float32(thr[j]):
                    P[a, i] = -P[a, i]
            else:
                u = np.floor(np.random.random() * S)            # integer uniform in [0, 2^bits)
                if u < thr[j]:
                    P[a, i] = -P[a, i]


def _poisson_inv(u, lam, bits):
    """Poisson(lam) by inversion of a bits-wide uniform against the CDF (float32 at bits = 32)."""
    kmax = int(lam + 12 * np.sqrt(lam) + 20)
    k = np.arange(kmax)
    from scipy.stats import poisson
    cdf = poisson.cdf(k, lam)
    if bits == 32:
        cdf = cdf.astype(np.float32); uu = u.astype(np.float32)
    else:
        S = 2.0 ** bits; cdf = np.round(cdf * S); uu = np.floor(u * S)
    return np.searchsorted(cdf, uu, side='right').astype(np.int64)


def run_pf_d1(W, N, seed, bits, S0):
    rng = np.random.default_rng([seed, 1])
    n, q, sens, nb, beta = W['n'], W['q'], W['sens'], W['nb'], W['beta']
    hid = h1.hidden_sites(W)
    pi = h1.stationary(S0, nb, beta)
    init = np.random.default_rng([seed, 0]).choice(len(pi), size=max(N, h1.NMAX), p=pi)[:N]
    P = S0[init].astype(np.int64).copy()
    dE = np.array([-8.0, -4.0, 0.0, 4.0, 8.0]); acc = 1.0 / (1.0 + np.exp(beta * dE))
    thr = acc.copy() if bits == 32 else np.round(acc * 2.0 ** bits)
    tp = 0.0; Ls, Lh = [], []
    for k in range(len(W['t'])):
        gap = W['t'][k] - tp; tp = W['t'][k]
        nev = _poisson_inv(rng.random(N), n * gap, bits)
        _d1_propagate(P, nb, thr, bits, nev, int(rng.integers(2 ** 31 - 1)))
        y = W['y'][k]
        lik = np.prod(np.where(P[:, sens] == y[None, :], 1 - q, q), axis=1)
        Ls.append(-np.log(lik.mean())); w = lik / lik.sum()
        tr = W['truth'][k][hid] > 0
        Wp = (w[:, None] * (P[:, hid] > 0)).sum(0); pcl = (N * Wp + 0.5) / (N + 1)
        Lh.append(float(np.mean(-np.log(np.where(tr, pcl, 1 - pcl)))))
        cs = np.cumsum(w); cs[-1] = 1.0
        P = P[np.searchsorted(cs, (rng.random() + np.arange(N)) / N)].copy()
    return np.array(Ls), np.array(Lh)


# ---------------------------------------------------------------- E: uniformization in emulated 32-bit fixed point
def _fx(x):
    return np.round(x / FX) * FX


def propagate_fx(U, p, t, tol):
    if t <= 0:
        return p, 0
    a = U.Lam * t
    kmax = int(a + 10 * np.sqrt(a) + 30)
    logw = -a; w = _fx(np.exp(logw))
    out = _fx(w * p); v = p; acc = w; k = 0
    while k < kmax and 1 - acc > tol:
        k += 1
        v = _fx(U.PT @ v)
        logw += np.log(a) - np.log(k); w = _fx(np.exp(logw))
        out = _fx(out + w * v); acc += w
    return _fx(out / out.sum()), k            # renormalise as H1 does (one divide per state)


def run_exact_fx(W, S, U, pi, tol):
    q, sens = W['q'], W['sens']; hid = h1.hidden_sites(W)
    Ssens = S[:, sens]; bitp = (S > 0).astype(float)
    p = _fx(pi.copy()); tp = 0.0; Ls, Lh, K = [], [], []
    for k in range(len(W['t'])):
        p, nk = propagate_fx(U, p, W['t'][k] - tp, tol); tp = W['t'][k]; K.append(nk)
        y = W['y'][k]
        lik = np.prod(np.where(Ssens == y[None, :], 1 - q, q), axis=1)
        pred = float(p @ lik); pred = max(pred, 1e-300); Ls.append(-np.log(pred))
        p = _fx(p * lik / pred)
        m = (bitp.T @ p)[hid]; tr = W['truth'][k][hid] > 0
        Lh.append(float(np.mean(-np.log(np.clip(np.where(tr, m, 1 - m), 1e-300, None)))))
    return np.array(Ls), np.array(Lh), np.array(K)


# ---------------------------------------------------------------- jobs
def job(arg):
    seed, mode, N = arg
    W = h1.simulate_world(4, M, Q, R, h1.BETA_C, T, seed)
    S0 = h1.all_states(W['n'])
    res = dict(seed=seed, N=N, nobs=len(W['t']), mode=mode)
    def reps(fn):
        out = []
        for rep in range(REPS):
            s, h = fn(seed * 100 + rep); out.append(dict(s=float(np.sum(s)), h=float(np.sum(h))))
        return out
    def cells(r, mode_, asym=False):
        def f(fs):
            o = pc.run_pf_cells(W, N, fs, r, mode=mode_, asym=asym, S0=S0); return o['s'], o['h']
        return f
    res['ideal'] = reps(cells(1.0, 0))
    if mode == 'codecheck':
        return res
    pi = h1.stationary(S0, W['nb'], W['beta']); U = h1.Uniformizer(*h1.generator(S0, W['nb'], W['beta']))
    E = h1.run_exact(W, S0, U, pi)
    Ufx = h1.Uniformizer(*h1.generator(S0, W['nb'], W['beta'])); Ufx.PT.data = _fx(Ufx.PT.data)   # rates in fixed point
    res.update(exact_s=float(E['exact_s'].sum()), exact_h=float(E['exact_h'].sum()),
               prior_s=float(E['prior_s'].sum()), prior_h=float(E['prior_h'].sum()))
    res['cells'] = {str(r): reps(cells(float(r), 1)) for r in RATIOS}
    res['cells_asym'] = {str(r): reps(cells(float(r), 1, asym=True)) for r in RATIOS}   # secondary (1:2 dwell), reported only
    res['d1'] = {str(b): reps(lambda fs, b=b: run_pf_d1(W, N, fs, b, S0)) for b in RUNGS}
    if N == 128:
        res['E'] = {}
        for tol in TOLS:
            s, h, K = run_exact_fx(W, S0, Ufx, pi, tol)
            res['E'][repr(tol)] = dict(s=float(s.sum()), h=float(h.sum()), terms_mean=float(K.mean()))
    return res


if __name__ == '__main__':
    mode = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    seeds = range(101, 125) if mode == 'codecheck' else range(201, 252)   # 249-251 replace the seen 201-203
    out = f'results/phys/p4b_{mode}_N{N}.json'
    done = json.load(open(out)) if os.path.exists(out) else []
    have = {d['seed'] for d in done}
    todo = [(s, mode, N) for s in seeds if s not in have]
    with Pool(4) as pool:
        for res in pool.imap_unordered(job, todo):
            done.append(res); done.sort(key=lambda d: d['seed']); json.dump(done, open(out, 'w'))
            print(len(done), res['seed'], flush=True)
