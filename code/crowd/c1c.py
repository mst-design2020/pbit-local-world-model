"""c1c: parallel logit proposals for many travelers + one Metropolis-Hastings accept/reject (exact)."""
import json, sys, time, math
import numpy as np
from numba import njit
import c1, c1b

@njit(cache=True)
def run_pm(od, route, loads, A, T, P, beta, q, nrounds, seed, rec, acc):
    np.random.seed(seed)
    N = od.shape[0]; K = A.shape[1]; E = A.shape[2]
    lg = np.zeros(K)
    newr = np.empty(N, np.int64); sel = np.zeros(N, np.int64)
    loads2 = np.empty(E, np.int64)
    for s in range(nrounds):
        lqf = 0.0; lqr = 0.0
        for i in range(N):
            sel[i] = 1 if np.random.random() < q else 0
            newr[i] = route[i]
        for i in range(N):
            if sel[i] == 0:
                continue
            m = od[i]; r0 = route[i]
            for r in range(K):
                c = 0.0
                for e in range(E):
                    if A[m, r, e]:
                        c += T[e, loads[e] - A[m, r0, e] + 1]
                lg[r] = -beta * c
            mx = lg.max(); z = 0.0
            for r in range(K):
                z += math.exp(lg[r] - mx)
            r1 = c1._sample_cat(lg, np.random.random())
            newr[i] = r1
            lqf += lg[r1] - mx - math.log(z)
        for e in range(E):
            loads2[e] = loads[e]
        for i in range(N):
            if sel[i] and newr[i] != route[i]:
                m = od[i]
                for e in range(E):
                    loads2[e] += A[m, newr[i], e] - A[m, route[i], e]
        for i in range(N):
            if sel[i] == 0:
                continue
            m = od[i]; r0 = newr[i]
            for r in range(K):
                c = 0.0
                for e in range(E):
                    if A[m, r, e]:
                        c += T[e, loads2[e] - A[m, r0, e] + 1]
                lg[r] = -beta * c
            mx = lg.max(); z = 0.0
            for r in range(K):
                z += math.exp(lg[r] - mx)
            lqr += lg[route[i]] - mx - math.log(z)
        dphi = 0.0
        for e in range(E):
            dphi += P[e, loads2[e]] - P[e, loads[e]]
        la = -beta * dphi + lqr - lqf
        if la >= 0 or np.random.random() < math.exp(la):
            for i in range(N):
                route[i] = newr[i]
            for e in range(E):
                loads[e] = loads2[e]
            acc[s] = 1
        else:
            acc[s] = 0
        rec[s, :] = loads

def pm_chain(w, beta, od, rs, q, unit):
    A, T, P, K, E, N = w['A'], w['T'], w['P'], w['K'], w['E'], len(od)
    route = rs.integers(K, size=N); loads = A[od, route].sum(0).astype(np.int64)
    accs = []
    def pm(n):
        rec = np.zeros((n, E), np.int64); acc = np.zeros(n, np.int64)
        run_pm(od, route, loads, A, T, P, beta, q, n, int(rs.integers(1 << 30)), rec, acc)
        accs.append(acc)
        return rec.astype(np.int16)
    rec, ess, tau, ns, ok = c1.adaptive(pm, P, unit)
    return rec, ess, tau, ns, ok, float(np.concatenate(accs).mean())

if __name__ == '__main__':
    seed, bt = int(sys.argv[1]), float(sys.argv[2])
    M, per, G = 16, 4, 8
    N = M * per
    c1.CAP_UPD = 30_000_000
    w = c1.make_world(seed, N, G=G, M=M); beta = bt / w['tbar']
    od = np.repeat(np.arange(M), w['n_m'])
    rs = np.random.default_rng(seed)
    rec, ess, tau, ns, ok = c1b.g1_chain(w, beta, od, rs, 2000)
    g1 = ess / (ns * N); ref = rec; mean = rec.mean(0); cov = np.cov(rec.T, bias=True)
    print('G1 ess/upd', g1, 'reached', ok)
    for q in [float(x) for x in sys.argv[3].split(",")]:
        t = time.time()
        rec, ess, tau, ns, ok, a = pm_chain(w, beta, od, rs, q, float(N))
        em, ec, _ = c1.errs(rec, mean, cov)
        print(f'q={q} acc={a:.3f} ess/round={ess/ns:.5f} gain={ess/ns/g1:.2f} errcov_vs_G1={ec:.3f} reached={ok} t={time.time()-t:.0f}s')
