"""GPU latency of one decision ('day') for warm-started Gibbs on the edge-Ising grid model.

Fused kernel: one thread block holds the whole state in shared memory, runs k sweeps
(4 colours, one __syncthreads per colour) and accumulates Rao-Blackwell marginals, all in one
launch. Per-thread Philox random numbers (cuRAND device API). Measures
  (a) in-kernel time per sweep (large k, CUDA events),
  (b) end-to-end time per day: copy E fields host->device, one launch, copy E states and
      E marginals device->host, synchronise,
and samples board power with nvidia-smi while (b) runs in a loop.
Same 4-colouring and neighbour lists as code/hw/gen_pgibbs.py.

usage: python gpu_bench.py  (needs CuPy and an NVIDIA GPU; prints a JSON line per setting)
"""
import json, subprocess, threading, time
import numpy as np
import cupy as cp

SRC = r'''
#include <curand_kernel.h>
extern "C" __global__ void day(const float* H, float J, const int* ptr, const int* idx,
    const int* col, int E, int k, unsigned long long seed, unsigned long long offset,
    signed char* x_io, float* rb_out) {
  extern __shared__ unsigned char sh[];
  signed char* x = (signed char*)sh;
  int e = threadIdx.x;
  curandStatePhilox4_32_10_t st;
  float h = 0.f, acc = 0.f; int c = -1;
  if (e < E) { curand_init(seed, e, offset, &st); x[e] = x_io[e]; h = H[e]; c = col[e]; }
  __syncthreads();
  for (int s = 0; s < k; s++) {
    for (int cc = 0; cc < 4; cc++) {
      if (c == cc) {
        float f = h;
        for (int j = ptr[e]; j < ptr[e + 1]; j++) f += J * x[idx[j]];
        float p = 1.f / (1.f + __expf(-f));
        acc += p;
        x[e] = (curand_uniform(&st) < p) ? 1 : 0;
      }
      __syncthreads();
    }
  }
  if (e < E) { x_io[e] = x[e]; rb_out[e] = acc / k; }
}
'''


def grid(n):
    E = []
    for i in range(n):
        for j in range(n):
            if j + 1 < n: E.append(((i, j), (i, j + 1)))
            if i + 1 < n: E.append(((i, j), (i + 1, j)))
    inc = {}
    for e, (a, b) in enumerate(E):
        inc.setdefault(a, []).append(e); inc.setdefault(b, []).append(e)
    nb = [set() for _ in E]
    for l in inc.values():
        for a in l:
            for b in l:
                if a != b: nb[a].add(b)
    col = [(a[1] % 2) if a[0] == b[0] else 2 + a[0] % 2 for a, b in E]
    ptr = np.zeros(len(E) + 1, np.int32); idx = []
    for e, s in enumerate(nb):
        idx += sorted(s); ptr[e + 1] = len(idx)
    return len(E), ptr, np.array(idx, np.int32), np.array(col, np.int32)


def power_sampler(stop, out):
    while not stop.is_set():
        try:
            r = subprocess.run(['nvidia-smi', '--query-gpu=power.draw', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=5)
            out.append(float(r.stdout.strip().split('\n')[0]))
        except Exception:
            pass
        time.sleep(0.1)


def main():
    mod = cp.RawModule(code=SRC, options=('-use_fast_math',))
    kern = mod.get_function('day')
    info = subprocess.run(['nvidia-smi', '--query-gpu=name,clocks.sm,clocks.max.sm,driver_version', '--format=csv,noheader'],
                          capture_output=True, text=True).stdout.strip()
    print(json.dumps(dict(gpu=info, cupy=cp.__version__)))
    for n in (8, 16):
        E, ptr, idx, col = grid(n)
        threads = ((E + 31) // 32) * 32
        dptr, didx, dcol = cp.asarray(ptr), cp.asarray(idx), cp.asarray(col)
        x = cp.zeros(E, cp.int8); rb = cp.zeros(E, cp.float32)
        Hh = np.full(E, -3.4, np.float32)
        Hpin = cp.cuda.alloc_pinned_memory(E * 4); Hbuf = np.frombuffer(Hpin, np.float32, E); Hbuf[:] = Hh
        dH = cp.asarray(Hh)
        args = lambda k, off: (dH, np.float32(1.2), dptr, didx, dcol, np.int32(E), np.int32(k), np.uint64(1), np.uint64(off), x, rb)
        # (a) in-kernel time per sweep
        kern((1,), (threads,), args(10, 0), shared_mem=E); cp.cuda.Device().synchronize()
        res = dict(n=n, E=E)
        for K in (1024, 16384):
            s0, s1 = cp.cuda.Event(), cp.cuda.Event()
            s0.record(); kern((1,), (threads,), args(K, 1), shared_mem=E); s1.record(); s1.synchronize()
            res['us_per_sweep_k%d' % K] = cp.cuda.get_elapsed_time(s0, s1) * 1000 / K
        # (b) end-to-end per day, several k
        for k in (1, 16, 64, 256, 1024):
            xs_host = np.empty(E, np.int8); rb_host = np.empty(E, np.float32)
            reps = 2000 if k <= 64 else 300
            for warm in range(20):
                dH.set(Hbuf); kern((1,), (threads,), args(k, warm), shared_mem=E); x.get(out=xs_host); rb.get(out=rb_host)
            stop = threading.Event(); pw = []
            th = threading.Thread(target=power_sampler, args=(stop, pw)); th.start()
            t = []
            tend = time.time() + 3.0
            r = 0
            while r < reps or time.time() < tend:
                t0 = time.perf_counter()
                dH.set(Hbuf)
                kern((1,), (threads,), args(k, 100 + r), shared_mem=E)
                x.get(out=xs_host); rb.get(out=rb_host)
                cp.cuda.Device().synchronize()
                t.append(time.perf_counter() - t0); r += 1
            stop.set(); th.join()
            t = np.array(t) * 1e6
            res['day_k%d' % k] = dict(median_us=float(np.median(t)), p10_us=float(np.percentile(t, 10)),
                                     p90_us=float(np.percentile(t, 90)), reps=int(r),
                                     power_w_median=float(np.median(pw)) if pw else None)
        print(json.dumps(res))


if __name__ == '__main__':
    main()
