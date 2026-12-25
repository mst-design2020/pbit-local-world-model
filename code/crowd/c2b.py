"""c2b: G1 vs conflict-free parallel (PC) on scaled real networks, sparse routes. See PLAN_C2.md addendum."""
import os
TN_DIR = os.environ.get('TN_DIR', 'tn')  # TransportationNetworks *.tntp files
OUT_DIR = os.environ.get('OUT_DIR', 'out')
import sys, json, itertools, time, math
import numpy as np
import networkx as nx
from numba import njit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1, c2

def world(name, N, seed, K=3):
    nz, ft, links = c2.read_net(f'{TN_DIR}/{name}_net.tntp')
    od = c2.read_trips(f'{TN_DIR}/{name}_trips.tntp')
    G, src, dst = c2.build_graph(nz, ft, links)
    keys = [k for k in sorted(od) if src(k[0]) in G and dst(k[1]) in G]
    dem = np.array([od[k] for k in keys])
    rng = np.random.default_rng(seed)
    cnt = rng.multinomial(N, dem / dem.sum())
    sel = [(k, c) for k, c in zip(keys, cnt) if c > 0]
    E = len(links)
    rptr = [0]; ridx = []; n_m = []
    for (o, d), c in sel:
        try:
            ps = list(itertools.islice(nx.shortest_simple_paths(G, src(o), dst(d), weight='w'), K))
        except nx.NetworkXNoPath:
            continue
        while len(ps) < K: ps.append(ps[-1])
        for p in ps:
            ridx += [G.edges[u, v]['k'] for u, v in zip(p[:-1], p[1:])]
            rptr.append(len(ridx))
        n_m.append(c)
    M = len(n_m); n_m = np.array(n_m, np.int64); N = int(n_m.sum())
    rptr = np.array(rptr, np.int64); ridx = np.array(ridx, np.int64)
    scale = N / dem.sum()
    cap = np.array([l[2] for l in links]) * scale
    cap = np.where(cap > 0, cap, np.inf)   # links with no capacity given: no congestion
    t0 = np.array([l[3] for l in links])
    xmax = N * K + 2
    x = np.arange(xmax + 1)
    T = (t0[:, None] * (1 + 0.15 * (x[None, :] / cap[:, None]) ** 4)).astype(np.float64); T[:, 0] = 0
    P = np.cumsum(T, 1)
    # union link lists per OD (for conflicts) and users per link
    uptr = [0]; uidx = []
    users = np.zeros(E)
    for m in range(M):
        s = sorted(set(ridx[rptr[m * K]:rptr[m * K + K]].tolist()))
        uidx += s; uptr.append(len(uidx)); users[s] += n_m[m]
    uptr = np.array(uptr, np.int64); uidx = np.array(uidx, np.int64)
    tbar = float(np.mean([t0[ridx[rptr[j]:rptr[j + 1]]].sum() for j in range(M * K)]))
    # monitor links that can actually vary (in some but not all routes of an OD that uses them)
    var = np.zeros(E, bool)
    for m in range(M):
        sets = [set(ridx[rptr[m * K + r]:rptr[m * K + r + 1]].tolist()) for r in range(K)]
        allr = set.intersection(*sets); anyr = set.union(*sets)
        for e in anyr - allr: var[e] = True
    cand = np.where(var)[0]
    mon = cand[np.argsort(-users[cand])][:100]
    return dict(M=M, K=K, E=E, N=N, n_m=n_m, rptr=rptr, ridx=ridx, uptr=uptr, uidx=uidx,
                T=T, P=P, tbar=tbar, mon=mon.astype(np.int64), f=float(users.max() / N))

@njit(cache=True)
def _cost(T, loads, rptr, ridx, j):
    c = 0.0
    for t in range(rptr[j], rptr[j + 1]):
        e = ridx[t]; c += T[e, loads[e] + 1]
    return c

@njit(cache=True)
def _move(loads, rptr, ridx, j, d):
    for t in range(rptr[j], rptr[j + 1]):
        loads[ridx[t]] += d

@njit(cache=True)
def _update(i, od, route, loads, rptr, ridx, T, beta, K, lg):
    m = od[i]; r0 = route[i]
    _move(loads, rptr, ridx, m * K + r0, -1)
    for r in range(K):
        lg[r] = -beta * _cost(T, loads, rptr, ridx, m * K + r)
    r1 = c1._sample_cat(lg, np.random.random())
    route[i] = r1
    _move(loads, rptr, ridx, m * K + r1, 1)

@njit(cache=True)
def _phi(P, loads):
    s = 0.0
    for e in range(loads.shape[0]):
        s += P[e, loads[e]]
    return s

@njit(cache=True)
def run_g1(od, route, loads, rptr, ridx, T, P, beta, K, nsweeps, seed, mon, rec):
    np.random.seed(seed)
    N = od.shape[0]; lg = np.zeros(K)
    for s in range(nsweeps):
        for t in range(N):
            _update(np.random.randint(N), od, route, loads, rptr, ridx, T, beta, K, lg)
        rec[s, 0] = _phi(P, loads)
        for k in range(mon.shape[0]):
            rec[s, k + 1] = loads[mon[k]]

@njit(cache=True)
def run_pc(od, route, loads, rptr, ridx, uptr, uidx, T, P, beta, K, nrounds, seed, mon, rec, par):
    np.random.seed(seed)
    N = od.shape[0]; E = loads.shape[0]; lg = np.zeros(K)
    used = np.zeros(E, np.int64)
    for s in range(nrounds):
        used[:] = 0
        perm = np.random.permutation(N)
        c = 0
        for t in range(N):
            i = perm[t]; m = od[i]; ok = True
            for j in range(uptr[m], uptr[m + 1]):
                if used[uidx[j]]:
                    ok = False; break
            if not ok:
                continue
            for j in range(uptr[m], uptr[m + 1]):
                used[uidx[j]] = 1
            _update(i, od, route, loads, rptr, ridx, T, beta, K, lg)
            c += 1
        par[s] = c
        rec[s, 0] = _phi(P, loads)
        for k in range(mon.shape[0]):
            rec[s, k + 1] = loads[mon[k]]

def ess_rec(rec):
    taus = []
    for j in range(rec.shape[1]):
        if rec[:, j].var() > 1e-12:
            t = c1.iat(rec[:, j])
            if np.isfinite(t): taus.append(t)
    tmax = max(taus)
    return len(rec) / tmax

def chain(kind, w, beta, rs, target=2000, cap_units=None):
    od = np.repeat(np.arange(w['M']), w['n_m']); N = len(od); K = w['K']
    route = rs.integers(K, size=N)
    loads = np.zeros(w['E'], np.int64)
    for i in range(N):
        loads[w['ridx'][w['rptr'][od[i] * K + route[i]]:w['rptr'][od[i] * K + route[i] + 1]]] += 1
    recs = []; pars = []; n = 0; chunk = 2000
    while True:
        rec = np.zeros((chunk, 1 + len(w['mon']))); seed = int(rs.integers(1 << 30))
        if kind == 'G1':
            run_g1(od, route, loads, w['rptr'], w['ridx'], w['T'], w['P'], beta, K, chunk, seed, w['mon'], rec)
        else:
            par = np.zeros(chunk, np.int64)
            run_pc(od, route, loads, w['rptr'], w['ridx'], w['uptr'], w['uidx'], w['T'], w['P'], beta, K,
                   chunk, seed, w['mon'], rec, par)
            pars.append(par)
        thin = 1 if kind == 'G1' else 4   # PC: keep every 4th round (memory); ESS is still per round
        recs.append(rec[::thin].astype(np.float32)); n += chunk
        R = np.concatenate(recs); R = R[len(R) // 10:]
        ess = ess_rec(R)
        if ess >= target or n >= cap_units:
            return R, ess, n, ess >= target, (float(np.concatenate(pars).mean()) if pars else None)
        chunk = n

if __name__ == '__main__':
    PC_CAP = int(sys.argv[5]) if len(sys.argv) > 5 else 300_000
    name, seed, bt, N = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    t = time.time()
    w = world(name, N, seed)
    beta = bt / w['tbar']
    rs = np.random.default_rng(seed * 10 + int(bt))
    Rg, essg, ng, okg, _ = chain('G1', w, beta, rs, cap_units=300_000_000 // w['N'])
    Rp, essp, npc, okp, par = chain('PC', w, beta, rs, cap_units=PC_CAP)
    g1 = essg / (ng * w['N']); pc = essp / npc
    cg = np.cov(Rg[:, 1:].T); cp = np.cov(Rp[:, 1:].T)
    err = float(np.linalg.norm(cp - cg) / np.linalg.norm(cg))
    out = dict(net=name, seed=seed, bt=bt, N=w['N'], ods=w['M'], f=w['f'], inv_f=1 / w['f'],
               G1_ess=essg, G1_sweeps=ng, G1_reached=okg, G1_ess_per_update=g1,
               PC_ess=essp, PC_rounds=npc, PC_reached=okp, PC_ess_per_round=pc,
               mean_parallel=par, gain=pc / g1, err_cov=err, time=time.time() - t)
    json.dump(out, open(f'{OUT_DIR}/c2b_{name}_{seed}_{bt}.json', 'w'), indent=1, default=lambda v: v.item() if hasattr(v, 'item') else str(v))
    print(json.dumps(out, default=lambda v: v.item() if hasattr(v, 'item') else str(v)))
