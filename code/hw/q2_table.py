"""Q2: how many sweeps fit in one decision deadline on each platform (plan HW1 v2, stage C).

Inputs (all measured in this repo):
  results/hw/cpu_bench_*.jsonl  numba one core (seq) and colour-parallel (parN), sweeps only, plus Dijkstra
  results/hw/gpu_bench_t4_*.jsonl  Colab T4, fused kernel; day_k* = whole day incl. host<->GPU copies
  circuit clocks from Verilator (check_equiv.py): cycles/day = c0 + 4 k, c0 fitted from two k values
Per-day host work for the circuit and CPU (field prediction + evidence, O(E)) is measured below.
Circuit clock (15 / 45 / 100 MHz) and the link (latency, bandwidth) are scenarios, given on the command line.
usage: python q2_table.py cpu.jsonl gpu.jsonl cyc8_k16 cyc8_k1024 cyc16_k16 out.json
"""
import sys, json, time
import numpy as np

KS = [1, 16, 64, 256, 1024]
DEADLINES_US = [10, 30, 100, 300, 1000, 3000, 10000]
CLOCKS_MHZ = [15, 45, 100]
# link scenarios from the plan: (name, one-way latency us, bandwidth bytes/us)
LINKS = [('AXI same chip', 0.5, 1000.0), ('PCIe good', 2.0, 4000.0), ('PCIe poor', 20.0, 500.0)]


def host_field_us(E, reps=20000):
    m = np.random.rand(E); D = np.zeros(E); on = np.random.choice(E, max(2, E // 8), replace=False); y = np.random.rand(len(on))
    def f():
        q = 0.9 * m + 0.03; H = np.log(q / (1 - q)) - 1.0; D[:] = 0; D[on] += y; return H + D
    f(); t = time.perf_counter()
    for _ in range(reps): f()
    return (time.perf_counter() - t) / reps * 1e6


def fit_line(xs, ys):
    b, a = np.polyfit(np.array(xs, float), np.array(ys, float), 1)
    return float(a), float(b)          # fixed, per sweep


def max_k(deadline, fixed, per):
    return int(max(0, np.floor((deadline - fixed) / per)))


def main():
    cpu_f, gpu_f, c8a, c8b, c16a, outp = sys.argv[1:7]
    cpu = [json.loads(l) for l in open(cpu_f) if '"k"' in l]
    gpu = {r['n']: r for r in (json.loads(l) for l in open(gpu_f)) if 'n' in r}
    cyc = {8: fit_line([16, 1024], [int(c8a), int(c8b)])}
    cyc[16] = (int(c16a) - 4 * 16, 4.0)  # 4 cycles per sweep (one colour per clock), checked on 8x8
    res = {}
    for n in (8, 16):
        rows = [r for r in cpu if r['n'] == n]; E = rows[0]['E']; dj = rows[0]['dijkstra_us']; hf = host_field_us(E)
        host = hf + dj
        plat = {}
        a, b = fit_line([r['k'] for r in rows], [r['seq_us'] for r in rows])
        plat['CPU 1 core'] = (host + max(a, 0.0), b)
        thr = sorted(k for k in rows[0] if k.startswith('par'))
        best = min(thr, key=lambda t: fit_line([r['k'] for r in rows], [r[t] for r in rows])[1])
        a, b = fit_line([r['k'] for r in rows], [r[best] for r in rows])
        plat['CPU parallel (%s threads)' % best[3:-3]] = (host + max(a, 0.0), b)
        g = gpu[n]; a, b = fit_line(KS, [g['day_k%d' % k]['median_us'] for k in KS])
        plat['GPU T4 (whole day)'] = (dj + a, b)          # field work is inside the GPU day
        c0, cps = cyc[n]
        for mhz in CLOCKS_MHZ:
            for name, lat, bw in LINKS:
                io = 2 * lat + (E * 4 + E * 4) / bw        # write E fields, read E accumulators (32 bit)
                plat['circuit %d MHz, %s' % (mhz, name)] = (host + io + (c0 + E) / mhz, cps / mhz)  # + E read cycles
        tab = {p: dict(fixed_us=f, per_sweep_us=s, k_at={str(d): max_k(d, f, s) for d in DEADLINES_US}) for p, (f, s) in plat.items()}
        res[str(n)] = dict(E=E, host_field_us=hf, dijkstra_us=dj, platforms=tab)
    json.dump(res, open(outp, 'w'), indent=1)
    for n, r in res.items():
        print('%sx%s  E=%d  host field %.1f us, Dijkstra %.1f us' % (n, n, r['E'], r['host_field_us'], r['dijkstra_us']))
        print('  %-40s %9s %9s ' % ('platform', 'fixed us', 'us/sweep') + ' '.join('%7s' % ('%gus' % d) for d in DEADLINES_US))
        for p, v in r['platforms'].items():
            print('  %-40s %9.1f %9.3f ' % (p, v['fixed_us'], v['per_sweep_us']) + ' '.join('%7d' % v['k_at'][str(d)] for d in DEADLINES_US))


if __name__ == '__main__':
    main()
