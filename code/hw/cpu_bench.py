"""CPU latency of one decision for warm-started Gibbs on the edge-Ising grid model.

Two versions with the same 4-colouring as the circuit:
  seq : numba, one core, colour by colour;
  par : numba prange over the variables of one colour (threads = numba.get_num_threads()).
Per day: k sweeps with Rao-Blackwell accumulation, random numbers drawn inside the timed loop (the day's fields are already in memory),
plus a separately timed shortest path (Dijkstra, code/ts/ts1core.dijkstra_path).
usage: python cpu_bench.py [threads ...]   prints one JSON line per setting
"""
import sys, os, json, time
import numpy as np
from numba import njit, prange, set_num_threads, get_num_threads
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ts'))
from ts1core import make_grid, dijkstra_path
from gen_pgibbs import neighbours, colours


@njit(cache=True)
def sweeps_seq(x, H, J, ptr, idx, cidx, cptr, k, rb):
    for s in range(k):
        for c in range(4):
            for q in range(cptr[c], cptr[c + 1]):
                e = cidx[q]
                f = H[e]
                for j in range(ptr[e], ptr[e + 1]):
                    f += J * x[idx[j]]
                p = 1.0 / (1.0 + np.exp(-f))
                rb[e] += p
                x[e] = 1 if np.random.random() < p else 0


@njit(parallel=True, cache=True)
def sweeps_par(x, H, J, ptr, idx, cidx, cptr, k, rb):
    for s in range(k):
        for c in range(4):
            for q in prange(cptr[c], cptr[c + 1]):
                e = cidx[q]
                f = H[e]
                for j in range(ptr[e], ptr[e + 1]):
                    f += J * x[idx[j]]
                p = 1.0 / (1.0 + np.exp(-f))
                rb[e] += p
                x[e] = 1 if np.random.random() < p else 0


def setup(n):
    nb, col = neighbours(n), np.array(colours(n))
    E = len(nb)
    ptr = np.zeros(E + 1, np.int64); idx = np.array([f for s in nb for f in s], np.int64)
    for e, s in enumerate(nb): ptr[e + 1] = ptr[e] + len(s)
    cidx = np.argsort(col, kind='stable'); cptr = np.searchsorted(col[cidx], np.arange(5))
    return E, ptr, idx, cidx.astype(np.int64), cptr.astype(np.int64)


def timeit(f, reps):
    f(); t = []
    for _ in range(reps):
        t0 = time.perf_counter(); f(); t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1e6)


def main():
    threads = [int(a) for a in sys.argv[1:]] or [get_num_threads()]
    info = dict(cpu=open('/proc/cpuinfo').read().split('model name')[1].split('\n')[0].strip(': '), cores=os.cpu_count())
    print(json.dumps(info))
    for n in (8, 16):
        E, ptr, idx, cidx, cptr = setup(n)
        g = make_grid(n)
        w = np.random.RandomState(0).uniform(1, 2, g['E'])
        dj = timeit(lambda: dijkstra_path(w, g['aptr'], g['anode'], g['aedge'], g['src'], g['dst'], n * n), 500)
        H = np.full(E, -3.4); x = np.zeros(E, np.int8); rb = np.zeros(E)
        for k in (1, 16, 64, 256, 1024):
            reps = 300 if k <= 64 else 50
            res = dict(n=n, E=E, k=k, dijkstra_us=dj)
            res['seq_us'] = timeit(lambda: sweeps_seq(x, H, 1.2, ptr, idx, cidx, cptr, k, rb), reps)
            for th in threads:
                set_num_threads(th)
                res['par%d_us' % th] = timeit(lambda: sweeps_par(x, H, 1.2, ptr, idx, cidx, cptr, k, rb), reps)
            print(json.dumps(res))


if __name__ == '__main__':
    main()
