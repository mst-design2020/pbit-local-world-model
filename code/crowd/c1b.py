"""c1b: conflict-free parallel updates (PC) vs one-at-a-time Gibbs (G1). See PLAN_C1.md addendum."""
import json, sys, time
import numpy as np
from numba import njit
import c1
PC_UNIT = 10.0

@njit(cache=True)
def run_pc(od, route, loads, A, U, T, beta, nrounds, seed, rec, par):
    np.random.seed(seed)
    N = od.shape[0]; K = A.shape[1]; E = A.shape[2]
    lg = np.zeros(K)
    used = np.zeros(E, np.int64)
    for s in range(nrounds):
        used[:] = 0
        perm = np.random.permutation(N)
        cnt = 0
        for t in range(N):
            i = perm[t]; m = od[i]
            ok = True
            for e in range(E):
                if U[m, e] and used[e]:
                    ok = False; break
            if not ok:
                continue
            for e in range(E):
                if U[m, e]:
                    used[e] = 1
            cnt += 1
            # its conditional depends only on links in U[m], untouched by others chosen this round
            r0 = route[i]
            for e in range(E):
                loads[e] -= A[m, r0, e]
            for r in range(K):
                c = 0.0
                for e in range(E):
                    if A[m, r, e]:
                        c += T[e, loads[e] + 1]
                lg[r] = -beta * c
            r1 = c1._sample_cat(lg, np.random.random())
            route[i] = r1
            for e in range(E):
                loads[e] += A[m, r1, e]
        rec[s, :] = loads
        par[s] = cnt

def g1_chain(w, beta, od, rs, target):
    A, T, P, K, E, N = w['A'], w['T'], w['P'], w['K'], w['E'], len(od)
    route = rs.integers(K, size=N); loads = A[od, route].sum(0).astype(np.int64)
    def g1(n):
        rec = np.zeros((n, E), np.int64)
        c1.run_g1(od, route, loads, A, T, beta, n, int(rs.integers(1 << 30)), rec)
        return rec.astype(np.int16)
    old = c1.ESS_TARGET; c1.ESS_TARGET = target
    out = c1.adaptive(g1, P, N)
    c1.ESS_TARGET = old
    return out

def pc_chain(w, beta, od, rs):
    A, T, P, K, E, N = w['A'], w['T'], w['P'], w['K'], w['E'], len(od)
    U = (A.sum(1) > 0).astype(np.int64)
    route = rs.integers(K, size=N); loads = A[od, route].sum(0).astype(np.int64)
    pars = []
    def pc(n):
        rec = np.zeros((n, E), np.int64); par = np.zeros(n, np.int64)
        run_pc(od, route, loads, A, U, T, beta, n, int(rs.integers(1 << 30)), rec, par)
        pars.append(par)
        return rec.astype(np.int16)
    # cap: 1e6 rounds (memory); a round updates several people at once
    rec, ess, tau, ns, ok = c1.adaptive(pc, P, PC_UNIT)
    return rec, ess, tau, ns, ok, float(np.concatenate(pars).mean())

def small(seed, N, bt, out):
    w = c1.make_world(seed, N); beta = bt / w['tbar']
    od = np.repeat(np.arange(w['M']), w['n_m'])
    mean, cov = c1.exact(w, beta)
    rs = np.random.default_rng(seed * 7 + N + int(bt))
    rec, ess, tau, ns, ok = g1_chain(w, beta, od, rs, 2000)
    em, ec, _ = c1.errs(rec, mean, cov)
    res = dict(kind='small', seed=seed, N=N, bt=bt,
               G1=dict(ess_per_update=ess / (ns * N), err_cov=ec, reached=ok))
    rec, ess, tau, ns, ok, par = pc_chain(w, beta, od, rs)
    em, ec, c = c1.errs(rec, mean, cov)
    res['PC'] = dict(ess_per_round=ess / ns, err_cov=ec, err_mean=em, reached=ok, mean_parallel=par,
                     regret=c1.sensor_regret(c, cov))
    res['gain'] = res['PC']['ess_per_round'] / res['G1']['ess_per_update']
    json.dump(res, open(out, 'w'), indent=1, default=float)

def large(seed, bt, out, G=8, M=16, per=4):
    global PC_UNIT
    N = M * per
    c1.CAP_UPD = 100_000_000; PC_UNIT = float(N)
    w = c1.make_world(seed, N, G=G, M=M); beta = bt / w['tbar']
    od = np.repeat(np.arange(M), w['n_m'])
    rs = np.random.default_rng(seed * 11 + int(bt))
    t = time.time()
    ref, essr, _, nsr, okr = g1_chain(w, beta, od, rs, 20000)
    mean = ref.mean(0); cov = np.cov(ref.T, bias=True)
    rec, ess, tau, ns, ok = g1_chain(w, beta, od, rs, 2000)
    em, ec, _ = c1.errs(rec, mean, cov)
    res = dict(kind='large', seed=seed, N=N, M=M, G=G, bt=bt, E=w['E'], ref_ess=essr, ref_reached=okr,
               G1=dict(ess_per_update=ess / (ns * N), err_cov_vs_ref=ec, reached=ok))
    rec, ess, tau, ns, ok, par = pc_chain(w, beta, od, rs)
    em, ec, c = c1.errs(rec, mean, cov)
    res['PC'] = dict(ess_per_round=ess / ns, err_cov_vs_ref=ec, err_mean_vs_ref=em, reached=ok, mean_parallel=par)
    res['gain'] = res['PC']['ess_per_round'] / res['G1']['ess_per_update']
    res['time'] = time.time() - t
    json.dump(res, open(out, 'w'), indent=1, default=float)

if __name__ == '__main__':
    if sys.argv[1] == 'small':
        small(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5])
    else:
        large(int(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
    print(sys.argv[-1], 'done')
