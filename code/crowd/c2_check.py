"""c2 L2 check: Sioux Falls with demand scaled to ~300 travelers; PC gain vs mean simultaneous count."""
import os
TN_DIR = os.environ.get('TN_DIR', 'tn')  # TransportationNetworks *.tntp files
OUT_DIR = os.environ.get('OUT_DIR', 'out')
import sys, json, itertools
import numpy as np
import networkx as nx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1, c1b, c2

def world(Ntarget=300, K=3, seed=7):
    nz, ft, links = c2.read_net(f'{TN_DIR}/SiouxFalls_net.tntp')
    od = c2.read_trips(f'{TN_DIR}/SiouxFalls_trips.tntp')
    G, src, dst = c2.build_graph(nz, ft, links)
    keys = sorted(od); dem = np.array([od[k] for k in keys])
    rng = np.random.default_rng(seed)
    cnt = rng.multinomial(Ntarget, dem / dem.sum())
    sel = [(k, c) for k, c in zip(keys, cnt) if c > 0]
    M = len(sel); E = len(links)
    A = np.zeros((M, K, E), np.int64)
    for m, ((o, d), c) in enumerate(sel):
        ps = list(itertools.islice(nx.shortest_simple_paths(G, src(o), dst(d), weight='w'), K))
        while len(ps) < K: ps.append(ps[-1])
        for r, p in enumerate(ps):
            for u, v in zip(p[:-1], p[1:]):
                A[m, r, G.edges[u, v]['k']] = 1
    scale = Ntarget / dem.sum()
    cap = np.array([l[2] for l in links]) * scale
    t0 = np.array([l[3] for l in links])
    N = int(cnt.sum()); xmax = N * K + 2
    x = np.arange(xmax + 1)
    T = t0[:, None] * (1 + 0.15 * (x[None, :] / cap[:, None]) ** 4); T[:, 0] = 0
    P = np.cumsum(T, 1)
    n_m = np.array([c for _, c in sel], np.int64)
    tbar = float(np.mean([(A[m, r] * t0).sum() for m in range(M) for r in range(K)]))
    return dict(A=A, T=T, P=P, M=M, K=K, E=E, n_m=n_m, tbar=tbar), N

if __name__ == '__main__':
    bt = float(sys.argv[1])
    w, N = world()
    beta = bt / w['tbar']
    od = np.repeat(np.arange(w['M']), w['n_m'])
    c1.CAP_UPD = 30_000_000; c1b.PC_UNIT = float(N)
    rs = np.random.default_rng(int(bt) + 99)
    rec, ess, tau, ns, ok = c1b.g1_chain(w, beta, od, rs, 2000)
    g1 = ess / (ns * N); mean = rec.mean(0); cov = np.cov(rec.T, bias=True)
    rec2, ess2, tau2, ns2, ok2, par = c1b.pc_chain(w, beta, od, rs)
    em, ec, _ = c1.errs(rec2, mean, cov)
    out = dict(bt=bt, N=N, ods=w['M'], G1_ess_per_update=g1, G1_reached=ok,
               PC_ess_per_round=ess2 / ns2, PC_reached=ok2, mean_parallel=par,
               gain=(ess2 / ns2) / g1, PC_err_cov_vs_G1=ec)
    out['ratio_gain_to_parallel'] = out['gain'] / par
    json.dump(out, open(f'{OUT_DIR}/check_bt{bt}.json', 'w'), indent=1)
    print(json.dumps(out))
