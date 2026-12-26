# Colab version of the Thompson-sampling line (no Google Drive): clones the public repository at main,
# reruns a few runs and compares them with the saved results, then recomputes every table of report/ts.
# Run all cells from the top. Results are printed in the notebook.
import json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def md(s): return dict(cell_type='markdown', metadata={}, source=s.strip('\n').splitlines(True))
def code(s): return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n').splitlines(True))


cells = [md(r'''
# Thompson sampling with Ising-type posteriors on a road network (TS1–TS4)

Colab companion to the technical report `report/ts/report.pdf` in https://github.com/mst-design2020/pbit-local-world-model (section "Separate line: Thompson sampling with Ising-type posteriors" in the README). Everything is a software simulation on a CPU (NumPy and Numba); no p-bit hardware is used. No Google Drive is needed.

**Problem.** Each road segment of an n×n grid is congested or free; the congestion pattern is drawn from a ferromagnetic Ising prior on the line graph, and only the travel times on the chosen route are observed. The posterior is again an Ising model, so Thompson sampling needs one posterior sample per day. The samplers compared are monotone coupling from the past (`PCFTP`), warm-started Gibbs chains with k sweeps per day (`G1`, `G16`, ...), Swendsen–Wang (`SW4`, ...), SMC (`SMC16k16`, ...), mean field (`MF`) and an independent model (`IND`), under one operation count.

**What it runs**
0. Setup: clone the repository (main branch, about 200 MB with the raw results).
1. Quick check (about 1 CPU minute): two instances, one repetition each, compared with the saved runs (regret and operation count must match exactly).
2. Recompute the tables of the report from the saved raw results (seconds): stages 1, 1s, 2, 3 and 4, the shared-noise sensitivity analysis (Section 6.6) and the check that the queue-driven update does not leave the posterior invariant (Section 7).
3. Optional: rerun the first 8 instances of the stage 3 primary condition with the methods within the G16 budget (about 5 CPU minutes) and compare with the saved runs.
'''),
 md('## 0. Setup'),
 code(r'''
import os, subprocess, sys, json
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '1'   # single-threaded BLAS, as in the runs
if not os.path.isdir('pbit-local-world-model'):
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/mst-design2020/pbit-local-world-model.git'], check=True)
os.chdir('pbit-local-world-model')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'numba', 'networkx', 'scipy'], check=True)
import numpy, numba; print('NumPy', numpy.__version__, 'Numba', numba.__version__, '|', os.cpu_count(), 'CPU')
TS = 'code/ts'
def run(*args):
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    print(r.stdout[-6000:]); print(r.stderr[-2000:]); r.check_returncode()
'''),
 md(r'''
## 1. Quick check
`ts2run.py n snr J instance rep_from rep_to out.json methods` runs one instance. The first call compiles the Numba kernels (about 30 s).
'''),
 code(r'''
CHECKS = [(16, 'mid', 1.2, 401, 'results/ts/ts3_main', 'OR,G1,G16,SW4,MF'),
          (16, 'mid', 1.2, 501, 'results/ts/ts4_main', 'OR,G1,G16,SW4,SMC16k16,PCFTP')]
ok = True
for n, snr, J, inst, d, meth in CHECKS:
    out = f'/tmp/check_{inst}.json'
    run(f'{TS}/ts2run.py', str(n), snr, str(J), str(inst), '0', '1', out, meth)
    a = json.load(open(out))['reps']['0']
    b = json.load(open(f'{d}/n{n}_{snr}_J{J}_i{inst}.json'))['reps']['0']
    for m in a:
        same = abs(a[m]['R'] - b[m]['R']) < 1e-9 and a[m]['ops_total'] == b[m]['ops_total']
        ok &= same
        print(f'instance {inst} {m:9s} regret {a[m]["R"]:9.3f} (saved {b[m]["R"]:9.3f})  ops {a[m]["ops_total"]:.3e}  {"same" if same else "DIFFERENT"}')
print('ALL SAME' if ok else 'SOME DIFFER')
'''),
 md(r'''
## 2. Recompute the tables of the report
Stage 1 (Section 6.1, T1), stage 1s (screening), stage 2 (U1, U2, U3 and the weight sensitivity, Sections 6.1–6.3), stage 3 (Section 6.4), stage 4 (V1, V2, Section 6.5), descriptive stage 4 results, the shared-noise sensitivity analysis (Section 6.6) and the GQ check (Section 7).
'''),
 code(r'''
run(f'{TS}/analyze_ts1.py', 'results/ts/main')
'''),
 code(r'''
run(f'{TS}/analyze_ts1s.py', 'results/ts/screen')
'''),
 code(r'''
run(f'{TS}/analyze_ts2.py', 'results/ts/ts2_main')
'''),
 code(r'''
run(f'{TS}/analyze_ts3.py', 'results/ts/ts3_main')
'''),
 code(r'''
run(f'{TS}/analyze_ts4.py', 'results/ts/ts4_main')
run(f'{TS}/ts4_descriptive.py', 'results/ts/ts4_main')
'''),
 code(r'''
run(f'{TS}/analyze_noise_sens.py', 'results/ts/noise_sens/ts3', 'results/ts/noise_sens/ts4', '/tmp/analysis_noise_sens.json')
'''),
 code(r'''
run(f'{TS}/ts4_gq_check.py')
'''),
 md(r'''
## 3. Optional: rerun part of stage 3
The first 8 instances of the stage 3 primary condition (16×16, J = 1.2, medium SNR, 2 repetitions) with the methods whose operation count is within that of G16, compared with the saved runs.
'''),
 code(r'''
from concurrent.futures import ThreadPoolExecutor
METH = 'OR,G16,SW1,SW2,SW4,SW8,MF,IND'
insts = list(range(401, 409))
def one(i):
    out = f'/tmp/s3_{i}.json'
    subprocess.run([sys.executable, f'{TS}/ts2run.py', '16', 'mid', '1.2', str(i), '0', '2', out, METH], check=True, capture_output=True)
    return i, out
with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as ex:
    done = list(ex.map(one, insts))
ok = True
for i, out in done:
    a = json.load(open(out))['reps']; b = json.load(open(f'results/ts/ts3_main/n16_mid_J1.2_i{i}.json'))['reps']
    for r in a:
        for m in a[r]:
            ok &= abs(a[r][m]['R'] - b[r][m]['R']) < 1e-9 and a[r][m]['ops_total'] == b[r][m]['ops_total']
    print(i, 'G16', round(sum(a[r]['G16']['R'] for r in a) / 2, 1), 'SW4', round(sum(a[r]['SW4']['R'] for r in a) / 2, 1))
print('ALL SAME' if ok else 'SOME DIFFER')
'''),
]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                     language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
json.dump(nb, open(os.path.join(R, 'colab/ts_colab.ipynb'), 'w'), ensure_ascii=False, indent=1)
print('written colab/ts_colab.ipynb', len(cells), 'cells')
