"""c1: congestion-game Gibbs distribution, exact answer vs p-bit style samplers.
See PLAN_C1.md. numpy + numba + networkx.
"""
import itertools, json, math, sys, time
import numpy as np
import networkx as nx
from numba import njit

# ---------------------------------------------------------------- world
def make_world(seed, N, G=4, M=3, K=3):
    rng = np.random.default_rng(seed)
    D = nx.DiGraph()
    for i in range(G):
        for j in range(G):
            for di, dj in ((1, 0), (0, 1)):
                a, b = (i, j), (i + di, j + dj)
                if b[0] < G and b[1] < G:
                    D.add_edge(a, b, t0=float(rng.uniform(1, 2)))
                    D.add_edge(b, a, t0=float(rng.uniform(1, 2)))
    nodes = sorted(D.nodes())
    cands = [(a, b) for a in nodes for b in nodes
             if abs(a[0] - b[0]) + abs(a[1] - b[1]) >= 3]
    idx = rng.choice(len(cands), size=M, replace=False)
    ods = [cands[k] for k in idx]
    routes = []
    for o, d in ods:
        ps = list(itertools.islice(nx.shortest_simple_paths(D, o, d, weight='t0'), K))
        routes.append(ps)
    used = sorted({(p[k], p[k + 1]) for rs in routes for p in rs for k in range(len(p) - 1)})
    eid = {e: n for n, e in enumerate(used)}
    E = len(used)
    A = np.zeros((M, K, E), np.int64)
    for m, rs in enumerate(routes):
        for r, p in enumerate(rs):
            for k in range(len(p) - 1):
                A[m, r, eid[(p[k], p[k + 1])]] = 1
    t0 = np.array([D.edges[e]['t0'] for e in used])
    cap = (N / M) * rng.uniform(0.3, 0.6, size=E)
    n_m = np.full(M, N // M, np.int64)
    xmax = N * K + 2
    x = np.arange(xmax + 1)
    T = t0[:, None] * (1 + 0.15 * (x[None, :] / cap[:, None]) ** 4)   # T[e,x]=t_e(x)
    T[:, 0] = 0.0
    P = np.cumsum(T, axis=1)                                          # P[e,x]=sum_{k<=x} t_e(k)
    tbar = float(np.mean([(A[m, r] * t0).sum() for m in range(M) for r in range(K)]))
    return dict(seed=seed, N=N, M=M, K=K, E=E, A=A, T=T, P=P, n_m=n_m,
                t0=t0, cap=cap, tbar=tbar)

def comps(n, K):
    out = []
    for c in itertools.product(range(n + 1), repeat=K):
        if sum(c) == n:
            out.append(c)
    return np.array(out, np.int64)

def logmultinom(C):
    return np.array([math.lgamma(c.sum() + 1) - sum(math.lgamma(v + 1) for v in c) for c in C])

def phi_of_loads(P, L):
    # L: (..., E) ints
    E = P.shape[0]
    return P[np.arange(E), L].sum(-1)

# ---------------------------------------------------------------- exact
def exact(w, beta):
    M, K, A, P = w['M'], w['K'], w['A'], w['P']
    Cs = [comps(int(w['n_m'][m]), K) for m in range(M)]
    Ls = [C @ A[m] for m, C in enumerate(Cs)]
    lms = [logmultinom(C) for C in Cs]
    # iterate over first M-1 products, vectorize last
    E = w['E']
    S0 = 0.0; S1 = np.zeros(E); S2 = np.zeros((E, E))
    logs = []
    tot = []
    grids = list(itertools.product(*[range(len(C)) for C in Cs[:-1]]))
    # two passes: first max log weight
    mx = -np.inf
    for g in grids:
        base = sum(Ls[m][g[m]] for m in range(M - 1))
        L = base[None, :] + Ls[-1]
        lw = sum(lms[m][g[m]] for m in range(M - 1)) + lms[-1] - beta * phi_of_loads(P, L)
        mx = max(mx, lw.max())
    for g in grids:
        base = sum(Ls[m][g[m]] for m in range(M - 1))
        L = base[None, :] + Ls[-1]
        lw = sum(lms[m][g[m]] for m in range(M - 1)) + lms[-1] - beta * phi_of_loads(P, L)
        wt = np.exp(lw - mx)
        S0 += wt.sum(); S1 += wt @ L; S2 += (L * wt[:, None]).T @ L
    mean = S1 / S0
    cov = S2 / S0 - np.outer(mean, mean)
    return mean, cov

# ---------------------------------------------------------------- mean field (MSA)
def mean_field(w, beta, iters=5000):
    M, K, A, T = w['M'], w['K'], w['A'], w['T']
    n = w['n_m'].astype(float)
    p = np.full((M, K), 1.0 / K)
    E = w['E']
    for it in range(1, iters + 1):
        L = (n[:, None, None] * p[:, :, None] * A).sum((0, 1))
        # expected own-route time approx: t_e(L+1) evaluated at rounded load (linear interp)
        lo = np.floor(L).astype(int); fr = L - lo
        te = T[np.arange(E), lo + 1] * (1 - fr) + T[np.arange(E), lo + 2] * fr
        c = (A * te).sum(-1)
        q = np.exp(-beta * (c - c.min(1, keepdims=True))); q /= q.sum(1, keepdims=True)
        p = p + (q - p) / it
    mean = (n[:, None, None] * p[:, :, None] * A).sum((0, 1))
    cov = np.zeros((E, E))
    for m in range(M):
        Am = A[m].astype(float)
        mu = p[m] @ Am
        S = (p[m][:, None, None] * Am[:, :, None] * Am[:, None, :]).sum(0)
        cov += n[m] * (S - np.outer(mu, mu))
    return mean, cov

# ---------------------------------------------------------------- numba kernels
@njit(cache=True)
def _sample_cat(lg, u):
    mx = lg.max(); s = 0.0
    pr = np.exp(lg - mx); s = pr.sum()
    acc = 0.0
    for k in range(lg.shape[0]):
        acc += pr[k] / s
        if u < acc:
            return k
    return lg.shape[0] - 1

@njit(cache=True)
def run_g1(od, route, loads, A, T, beta, nsweeps, seed, rec):
    np.random.seed(seed)
    N = od.shape[0]; K = A.shape[1]; E = A.shape[2]
    lg = np.zeros(K)
    for s in range(nsweeps):
        for t in range(N):
            i = np.random.randint(N); m = od[i]; r0 = route[i]
            for e in range(E):
                loads[e] -= A[m, r0, e]
            for r in range(K):
                c = 0.0
                for e in range(E):
                    if A[m, r, e]:
                        c += T[e, loads[e] + 1]
                lg[r] = -beta * c
            r1 = _sample_cat(lg, np.random.random())
            route[i] = r1
            for e in range(E):
                loads[e] += A[m, r1, e]
        rec[s, :] = loads

@njit(cache=True)
def run_pb(od, bits, loads, A, T, beta, lam, nsweeps, seed, rec, valid):
    np.random.seed(seed)
    N = od.shape[0]; K = A.shape[1]; E = A.shape[2]
    ssum = bits.sum(1)
    nbad = 0
    for i in range(N):
        if ssum[i] != 1:
            nbad += 1
    for s in range(nsweeps):
        for t in range(N * K):
            i = np.random.randint(N); r = np.random.randint(K); m = od[i]
            sc = ssum[i]
            if bits[i, r] == 1:
                sc -= 1
                for e in range(E):
                    loads[e] -= A[m, r, e]
            # now bit off, loads exclude it, sc = count without it
            dphi = 0.0
            for e in range(E):
                if A[m, r, e]:
                    dphi += T[e, loads[e] + 1]
            dE = beta * dphi + lam * ((sc) ** 2 - (sc - 1) ** 2)   # E_on - E_off
            pon = 1.0 / (1.0 + math.exp(min(50.0, max(-50.0, dE))))
            old = ssum[i]
            if np.random.random() < pon:
                bits[i, r] = 1; ssum[i] = sc + 1
                for e in range(E):
                    loads[e] += A[m, r, e]
            else:
                bits[i, r] = 0; ssum[i] = sc
            if old == 1 and ssum[i] != 1:
                nbad += 1
            elif old != 1 and ssum[i] == 1:
                nbad -= 1
        rec[s, :] = loads
        valid[s] = 1 if nbad == 0 else 0

def run_ps(w, beta, q, nrounds, seed, route, od):
    rng = np.random.default_rng(seed)
    A, T = w['A'], w['T']
    E = w['E']; N = len(od); K = w['K']
    loads = A[od, route].sum(0)
    rec = np.zeros((nrounds, E), np.int64)
    Aod = A[od]                                   # N,K,E
    for s in range(nrounds):
        L0 = loads[None, :] - A[od, route]        # N,E
        tt = T[np.arange(E)[None, :], L0 + 1]     # N,E
        c = (Aod * tt[:, None, :]).sum(-1)        # N,K
        lg = -beta * c; lg -= lg.max(1, keepdims=True)
        pr = np.exp(lg); pr /= pr.sum(1, keepdims=True)
        new = (rng.random((N, 1)) > np.cumsum(pr, 1)).sum(1)
        new = np.minimum(new, K - 1)
        upd = rng.random(N) < q
        route = np.where(upd, new, route)
        loads = A[od, route].sum(0)
        rec[s] = loads
    return rec, route

def run_bk(w, beta, nsteps, seed, counts):
    rng = np.random.default_rng(seed)
    A, P, M, K = w['A'], w['P'], w['M'], w['K']
    Cs = [comps(int(w['n_m'][m]), K) for m in range(M)]
    Ls = [C @ A[m] for m, C in enumerate(Cs)]
    lms = [logmultinom(C) for C in Cs]
    cur = [int(np.where((Cs[m] == counts[m]).all(1))[0][0]) for m in range(M)]
    loads = sum(Ls[m][cur[m]] for m in range(M))
    E = w['E']
    rec = np.zeros((nsteps, E), np.int64)
    work = 0
    for s in range(nsteps):
        for _ in range(M):
            m = rng.integers(M)
            other = loads - Ls[m][cur[m]]
            L = other[None, :] + Ls[m]
            lw = lms[m] - beta * phi_of_loads(P, L)
            lw -= lw.max(); pr = np.exp(lw); pr /= pr.sum()
            cur[m] = int(rng.choice(len(pr), p=pr))
            loads = other + Ls[m][cur[m]]
            work += len(pr)
        rec[s] = loads
    return rec, work, cur

# ---------------------------------------------------------------- ESS
def iat(x):
    x = np.asarray(x, float); n = len(x)
    x = x - x.mean()
    v = x.var()
    if v <= 1e-12 or n < 20:
        return np.nan
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n] / (v * n)
    tau = 1.0;
    for Wn in range(1, n):
        tau = 1 + 2 * ac[1:Wn + 1].sum()
        if Wn >= 5 * tau:
            break
    return max(tau, 1.0)

def ess_min(rec, P):
    E = rec.shape[1]
    if len(rec) < 50:
        return np.nan, np.nan
    stats = [phi_of_loads(P, rec)] + [rec[:, e] for e in range(E) if rec[:, e].var() > 1e-12]
    taus = [iat(s) for s in stats]
    taus = [t for t in taus if np.isfinite(t)]
    tmax = max(taus) if taus else np.nan
    return len(rec) / tmax, tmax

def errs(rec, mean, cov):
    m = rec.mean(0); c = np.cov(rec.T, bias=True)
    return (float(np.linalg.norm(m - mean) / np.linalg.norm(mean)),
            float(np.linalg.norm(c - cov) / np.linalg.norm(cov)), c)

# ---------------------------------------------------------------- sensor decision
def sensor_obj(cov, pair):
    E = cov.shape[0]
    o = list(pair); u = [e for e in range(E) if e not in o]
    Soo = cov[np.ix_(o, o)] + 1e-9 * np.eye(2)
    Suo = cov[np.ix_(u, o)]
    cond = cov[np.ix_(u, u)] - Suo @ np.linalg.solve(Soo, Suo.T)
    return float(np.trace(cond))

def sensor_pick(cov):
    E = cov.shape[0]
    best = None
    for pr in itertools.combinations(range(E), 2):
        v = sensor_obj(cov, pr)
        if best is None or v < best[0]:
            best = (v, pr)
    return best[1]

def sensor_regret(cov_est, cov_true):
    opt = sensor_obj(cov_true, sensor_pick(cov_true))
    got = sensor_obj(cov_true, sensor_pick(cov_est))
    return (got - opt) / max(opt, 1e-12)

# ---------------------------------------------------------------- driver (adaptive length)
ESS_TARGET = 2000
CAP_UPD = 10_000_000

def adaptive(run_chunk, P, unit_updates, start=2000):
    """run_chunk(n) -> records (n,E) appended; grow until ESS>=target or cap."""
    recs = []; n_total = 0; chunk = start
    while True:
        r = run_chunk(chunk); recs.append(r); n_total += chunk
        rec = np.concatenate(recs)
        if len(rec) < 50:
            if n_total * unit_updates >= CAP_UPD:
                return rec, np.nan, np.nan, n_total, False
            chunk = n_total; continue
        burn = len(rec) // 10
        ess, tau = ess_min(rec[burn:], P)
        if (np.isfinite(ess) and ess >= ESS_TARGET) or n_total * unit_updates >= CAP_UPD:
            return rec[burn:], ess, tau, n_total, bool(np.isfinite(ess) and ess >= ESS_TARGET)
        chunk = n_total  # double

def solve_problem(seed, N, bt, out):
    w = make_world(seed, N)
    beta = bt / w['tbar']
    A, T, P, M, K, E = w['A'], w['T'], w['P'], w['M'], w['K'], w['E']
    od = np.repeat(np.arange(M), w['n_m'])
    t_ex = time.time()
    mean, cov = exact(w, beta)
    res = dict(seed=seed, N=N, bt=bt, E=E, exact_time=time.time() - t_ex)
    mf_m, mf_c = mean_field(w, beta)
    res['MF'] = dict(err_mean=float(np.linalg.norm(mf_m - mean) / np.linalg.norm(mean)),
                     err_cov=float(np.linalg.norm(mf_c - cov) / np.linalg.norm(cov)),
                     regret=sensor_regret(mf_c, cov))
    rs = np.random.default_rng(seed * 1000 + N * 10 + int(bt))
    # G1
    route = rs.integers(K, size=N); loads = A[od, route].sum(0).astype(np.int64)
    st = dict(route=route.copy(), loads=loads.copy(), k=0)
    def g1(n):
        rec = np.zeros((n, E), np.int64)
        run_g1(od, st['route'], st['loads'], A, T, beta, n, int(rs.integers(1 << 30)), rec)
        return rec
    rec, ess, tau, ns, ok = adaptive(g1, P, N)
    em, ec, c = errs(rec, mean, cov)
    upd = ns * N
    res['G1'] = dict(ess=ess, tau_sweeps=tau, sweeps=ns, updates=upd, work=upd * K, reached=ok,
                     err_mean=em, err_cov=ec, regret=sensor_regret(c, cov),
                     ess_per_work=ess / (upd * K), ess_per_update=ess / upd)
    # PB
    for cl in (1, 4, 16):
        lam = cl * bt   # lam = c * beta * tbar, energy in units where beta multiplies cost
        bits = np.zeros((N, K), np.int64); bits[np.arange(N), rs.integers(K, size=N)] = 1
        loads = np.zeros(E, np.int64)
        for i in range(N):
            for r in range(K):
                if bits[i, r]: loads += A[od[i], r]
        stp = dict(bits=bits, loads=loads, valid=[])
        def pb(n):
            rec = np.zeros((n, E), np.int64); val = np.zeros(n, np.int64)
            run_pb(od, stp['bits'], stp['loads'], A, T, beta, float(lam), n,
                   int(rs.integers(1 << 30)), rec, val)
            stp['valid'].append(val)
            return rec[val == 1]   # only states with one route per person
        rec, ess, tau, ns, ok = adaptive(pb, P, N * K)
        vf = float(np.concatenate(stp['valid']).mean())
        recv = rec
        d = dict(lam_c=cl, valid_frac=vf, sweeps=ns, updates=ns * N * K, reached=ok)
        if len(recv) > 100:
            essv, tauv = ess_min(recv, P)
            em, ec, c = errs(recv, mean, cov)
            # effective samples of valid states per bit update (conservative: ESS of valid subsequence)
            d.update(ess=essv, err_mean=em, err_cov=ec, regret=sensor_regret(c, cov),
                     ess_per_work=essv / (ns * N * K))
        res[f'PB{cl}'] = d
    # PS
    for q in (0.05, 0.2, 0.5, 1.0):
        stq = dict(route=rs.integers(K, size=N))
        def ps(n):
            rec, stq['route'] = run_ps(w, beta, q, n, int(rs.integers(1 << 30)), stq['route'], od)
            return rec
        rec, ess, tau, ns, ok = adaptive(ps, P, max(1.0, q * N), start=2000)
        em, ec, c = errs(rec, mean, cov)
        res[f'PS{q}'] = dict(ess=ess, tau_rounds=tau, rounds=ns, reached=ok,
                             err_mean=em, err_cov=ec, regret=sensor_regret(c, cov),
                             ess_per_round=ess / ns, work=ns * q * N * K,
                             ess_per_work=ess / (ns * q * N * K))
    # BK
    counts = [np.bincount(rs.integers(K, size=int(w['n_m'][m])), minlength=K) for m in range(M)]
    stb = dict(cur=None, counts=counts, work=0)
    Cs = [comps(int(w['n_m'][m]), K) for m in range(M)]
    def bk(n):
        rec, wk, cur = run_bk(w, beta, n, int(rs.integers(1 << 30)), stb['counts'])
        stb['counts'] = [Cs[m][cur[m]] for m in range(M)]
        stb['work'] += wk
        return rec
    rec, ess, tau, ns, ok = adaptive(bk, P, M * np.mean([len(C) for C in Cs]), start=2000)
    em, ec, c = errs(rec, mean, cov)
    res['BK'] = dict(ess=ess, tau_steps=tau, steps=ns, work=stb['work'], reached=ok,
                     err_mean=em, err_cov=ec, regret=sensor_regret(c, cov),
                     ess_per_work=ess / stb['work'])
    with open(out, 'w') as f:
        json.dump(res, f, indent=1, default=float)
    return res

if __name__ == '__main__':
    seed, N, bt, out = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    t = time.time()
    r = solve_problem(seed, N, bt, out)
    print(out, 'done', round(time.time() - t, 1), 's')
