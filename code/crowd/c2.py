"""c2: how many travelers can be updated simultaneously (exactly, conflict-free) on real road networks.
See PLAN_C2.md. Data: bstabler/TransportationNetworks *_net.tntp, *_trips.tntp."""
import os
TN_DIR = os.environ.get('TN_DIR', 'tn')  # TransportationNetworks *.tntp files
OUT_DIR = os.environ.get('OUT_DIR', 'out')
import sys, json, re, itertools, time
from multiprocessing import Pool
import numpy as np
import networkx as nx
from numba import njit

def read_net(path):
    meta = {}; links = []
    started = False
    for line in open(path):
        if line.startswith('<'):
            m = re.match(r'<([^>]+)>\s*(.*)', line.strip())
            if m: meta[m.group(1).strip()] = m.group(2).strip()
            continue
        s = line.strip()
        if not s or s.startswith('~'):
            continue
        p = s.replace(';', '').split()
        if len(p) < 5:
            continue
        links.append((int(p[0]), int(p[1]), float(p[2]), float(p[4])))  # init, term, cap, fft
    nz = int(meta['NUMBER OF ZONES']); ft = int(meta.get('FIRST THRU NODE', '1'))
    return nz, ft, links

def read_trips(path):
    od = {}; o = None
    for line in open(path):
        s = line.strip()
        if s.startswith('Origin'):
            o = int(s.split()[1]); continue
        if o is None or not s or s.startswith('<') or s.startswith('~'):
            continue
        for part in s.split(';'):
            part = part.strip()
            if ':' in part:
                d, v = part.split(':')
                d = int(d); v = float(v)
                if d != o and v > 0:
                    od[(o, d)] = od.get((o, d), 0) + v
    return od

def build_graph(nz, ft, links):
    # zones (< first thru node) are split so paths cannot pass through them
    G = nx.DiGraph()
    def src(n): return ('o', n) if n < ft else n
    def dst(n): return ('d', n) if n < ft else n
    for k, (a, b, cap, fft) in enumerate(links):
        G.add_edge(src(a), dst(b), w=max(fft, 1e-6), k=k)
    return G, src, dst

_G = None
def _init(G):
    global _G; _G = G

def _paths(args):
    o, d, K, src, dst = args
    try:
        it = nx.shortest_simple_paths(_G, src, dst, weight='w')
        ps = list(itertools.islice(it, K))
    except nx.NetworkXNoPath:
        return (o, d, None)
    ks = set()
    for p in ps:
        for u, v in zip(p[:-1], p[1:]):
            ks.add(_G.edges[u, v]['k'])
    return (o, d, sorted(ks))

@njit(cache=True)
def greedy_rounds(ptr, idx, dem, nlinks, nrounds, seed):
    np.random.seed(seed)
    n = dem.shape[0]
    out = np.zeros(nrounds)
    used = np.zeros(nlinks, np.int64)
    for s in range(nrounds):
        key = np.empty(n)
        for i in range(n):
            key[i] = np.random.exponential(1.0) / dem[i]
        order = np.argsort(key)
        used[:] = 0
        c = 0
        for t in range(n):
            i = order[t]
            ok = True
            for j in range(ptr[i], ptr[i + 1]):
                if used[idx[j]]:
                    ok = False; break
            if ok:
                for j in range(ptr[i], ptr[i + 1]):
                    used[idx[j]] = 1
                c += 1
        out[s] = c
    return out

def measure(name, K, nproc=4, nrounds=200):
    nz, ft, links = read_net(f'{TN_DIR}/{name}_net.tntp')
    od = read_trips(f'{TN_DIR}/{name}_trips.tntp')
    G, src, dst = build_graph(nz, ft, links)
    jobs = [(o, d, K, src(o), dst(d)) for (o, d), v in od.items() if round(v) >= 1
            and src(o) in G and dst(d) in G]
    t = time.time()
    with Pool(nproc, initializer=_init, initargs=(G,)) as pool:
        res = pool.map(_paths, jobs, chunksize=200)
    ptr = [0]; idx = []; dem = []
    for o, d, ks in res:
        if ks is None: continue
        idx += ks; ptr.append(len(idx)); dem.append(round(od[(o, d)]))
    ptr = np.array(ptr, np.int64); idx = np.array(idx, np.int64); dem = np.array(dem, float)
    cnt = greedy_rounds(ptr, idx, dem, len(links), nrounds, 12345 + K)
    # largest number of travelers whose candidate routes share one link (a clique)
    users = np.zeros(len(links))
    for i in range(len(dem)):
        users[idx[ptr[i]:ptr[i + 1]]] += dem[i]
    return dict(net=name, K=K, zones=nz, links=len(links), ods=len(dem), travelers=float(dem.sum()),
                mean_parallel=float(cnt.mean()), sd_parallel=float(cnt.std()),
                max_link_users_frac=float(users.max() / dem.sum()),
                mean_routes_links=float(np.diff(ptr).mean()), path_time=time.time() - t)

if __name__ == '__main__':
    name, K = sys.argv[1], int(sys.argv[2])
    r = measure(name, K)
    json.dump(r, open(f'{OUT_DIR}/{name}_K{K}.json', 'w'), indent=1)
    print(json.dumps(r))
