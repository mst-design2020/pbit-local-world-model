# Colab version of the changing-world line (report/dw; covers EX1, EX2, T1, T2a, not Q1). No Google Drive.
# Clones only the code (partial clone), reruns a few saved runs and checks they match exactly, reruns a reduced
# version of the T2a primary comparison, and optionally recomputes each registered analysis from the saved results.
import json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def md(s): return dict(cell_type='markdown', metadata={}, source=s.strip('\n').splitlines(True))
def code(s): return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n').splitlines(True))


cells = [md(r'''
# Greedy route choice on a changing grid: Monte Carlo error as exploration, and setting the averaging window from an online estimate of the rate of change (EX1, EX2, T1, T2a)

Colab companion to the technical report `report/dw/report.md` in https://github.com/mst-design2020/pbit-local-world-model. Everything is a software simulation on a CPU (NumPy and Numba); no p-bit hardware is used. No Google Drive is needed. Pre-registrations: osf.io/g4q6c (EX1), osf.io/fw8h2 (EX2), osf.io/fk82v (T1), osf.io/9ehyd (T2a). Q1 (osf.io/4keba) is described in the report but not covered here.

**What it runs**
0. Setup: a partial clone of the repository (code only; saved results are fetched file by file when needed).
1. Quick check (about 5 CPU minutes): one saved evaluation run each from EX1, EX2, T1 and T2a is run again and compared with the saved file. The mean regret must match exactly.
2. Reduced T2a (about 10 to 20 minutes on Colab's 2 CPUs): the primary comparison (estimate ρ and look up b in the table, against the same estimated belief with b = 64) on the first 8 of the 192 evaluation seeds, compared with the saved runs of the same seeds.
3. Optional: recompute each registered analysis from the full saved results. This downloads the saved runs of that study (EX1 7 MB, T1 110 MB, EX2 230 MB, T2a 1.3 GB).
'''),
 md('## 0. Setup'),
 code(r'''
import os, subprocess, sys, json
BRANCH = 'main'
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '1'
if not os.path.isdir('pbit-local-world-model'):
    subprocess.run(['git', 'clone', '--filter=blob:none', '--sparse', '--branch', BRANCH,
                    'https://github.com/mst-design2020/pbit-local-world-model.git'], check=True)
os.chdir('pbit-local-world-model')
subprocess.run(['git', 'sparse-checkout', 'set', '--no-cone', '/code/', '/results/dw/ex1/eval_cfg.json',
                '/results/dw/ex2/*.json', '/results/dw/t2/frozen_t2.json', '/results/dw/prior_q/'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'numba', 'networkx', 'scipy'], check=True)
import numpy, numba; print('NumPy', numpy.__version__, 'Numba', numba.__version__, '|', os.cpu_count(), 'CPU')
DW = os.path.abspath('code/dw')

def saved(path):
    """A saved result file at the cloned commit (fetched on demand)."""
    r = subprocess.run(['git', 'show', 'HEAD:' + path], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)

def run_line(line, out):
    """Run one job line '<out> <rho> <seed> <method> <ENV=VAL,...>' of the job lists, writing to out."""
    _, r, i, meth, env = line.split()
    e = dict(os.environ, **dict(kv.split('=', 1) for kv in env.split(',')))
    p = subprocess.run([sys.executable, 'dw2run_fast.py', '8', '1.2', 'mid', r, i, out, meth, '1000'], cwd=DW, env=e,
                       capture_output=True, text=True)
    if p.returncode: print(p.stderr[-3000:]); p.check_returncode()
    return json.load(open(out))

def jobs(*args):
    return subprocess.run([sys.executable, *args], cwd=DW, capture_output=True, text=True, check=True).stdout.splitlines()

def rel(path): return 'results/' + path.split('/results/', 1)[1]
'''),
 md(r'''
## 1. Quick check
One evaluation run from each of EX2, T1 and T2a (same job lines as in the evaluation) and one EX1 instance. The first run compiles the Numba kernels.
'''),
 code(r'''
ok = True
pick = {'EX2': ([l for l in jobs('gen_ex2_jobs.py', 'eval', '192') if '/D_A_r0.01_i2101.json' in l]),
        'T1': ([l for l in jobs('gen_t1_jobs.py', '192', '2301') if '/D_A_r0.01_i2301.json' in l]),
        'T2a': ([l for l in jobs('gen_t2_jobs.py', 'eval', '../../results/dw/t2/frozen_t2.json') if '/Etab_r0.03_i2601.json' in l])}
for name, lines in pick.items():
    line = lines[0]; out = f'/tmp/check_{name}.json'
    a = run_line(line, out)['methods']; b = saved(rel(line.split()[0]))['methods']
    for m in a:
        same = a[m]['Rmean'] == b[m]['Rmean']; ok &= same
        print(f'{name:4s} {m:10s} mean regret {a[m]["Rmean"]:.6f} (saved {b[m]["Rmean"]:.6f})  {"same" if same else "DIFFERENT"}')
# EX1: instance 1801, rho 0.003, main arms (as in run_ex1_eval.sh)
e = dict(os.environ, DW_WIN='16', DW_SHADOW='1024', DW_ISCALE='1', DW_EPS='0')
subprocess.run([sys.executable, 'dw2run.py', '8', '1.2', 'mid', '0.003', '1801', '/tmp/check_EX1.json',
                'WG16g,WGd16g,WG1024g,WGw1024g,WGl1024g,WGs1024g,WG16,WG1024', '1000'], cwd=DW, env=e, check=True)
a = json.load(open('/tmp/check_EX1.json'))['methods']; b = saved('results/dw/ex1/eval/main_r0.003_i1801.json')['methods']
for m in a:
    same = a[m]['Rmean'] == b[m]['Rmean']; ok &= same
    print(f'EX1  {m:10s} mean regret {a[m]["Rmean"]:.6f} (saved {b[m]["Rmean"]:.6f})  {"same" if same else "DIFFERENT"}')
print('ALL SAME' if ok else 'SOME DIFFER')
'''),
 md(r'''
## 2. Reduced T2a primary comparison
Arms "estimate + table" (`Etab`) and "estimate + b* = 64" (`Ebs`) on seeds 2601 to 2608 at all 8 ρ (128 runs). The ratio is computed as in the registered analysis (geometric mean over ρ of ratios of seed means) and compared with the same ratio from the saved runs of these seeds. With 8 seeds the ratio is noisy; the full result (192 seeds) is 0.962 [0.948, 0.977].
'''),
 code(r'''
from concurrent.futures import ProcessPoolExecutor
import numpy as np
SEEDS = range(2601, 2609)
sel = [l for l in jobs('gen_t2_jobs.py', 'eval', '../../results/dw/t2/frozen_t2.json')
       if int(l.split()[2]) in SEEDS and ('/Etab_' in l or '/Ebs_' in l)]
os.makedirs('/tmp/t2small', exist_ok=True)
def one(line):
    out = '/tmp/t2small/' + os.path.basename(line.split()[0])
    if not os.path.exists(out): run_line(line, out)
    return line
with ProcessPoolExecutor(os.cpu_count()) as ex:
    for k, _ in enumerate(ex.map(one, sel)):
        if k % 16 == 15: print(k + 1, 'of', len(sel), 'runs done', flush=True)
RHOS = sorted({float(l.split()[1]) for l in sel})
def G(get):
    X = {a: np.array([[get(a, r, i) for r in RHOS] for i in SEEDS]) for a in ('Etab', 'Ebs')}
    L = np.log(X['Etab'].mean(0) / X['Ebs'].mean(0)); return float(np.exp(L.mean())), np.exp(L)
mine = G(lambda a, r, i: json.load(open(f'/tmp/t2small/{a}_r{r:g}_i{i}.json'))['methods']['WGT1024g']['Rmean'])
theirs = G(lambda a, r, i: saved(f'results/dw/t2/eval/{a}_r{r:g}_i{i}.json')['methods']['WGT1024g']['Rmean'])
print('rerun: G =', round(mine[0], 4), ' per rho', np.round(mine[1], 3))
print('saved: G =', round(theirs[0], 4), ' per rho', np.round(theirs[1], 3))
print('same' if np.allclose(mine[1], theirs[1], rtol=0, atol=0) else 'DIFFERENT')
'''),
 md(r'''
## 3. Optional: recompute the registered analyses from the saved results
Each cell downloads the saved runs of one study and runs its registered analysis command. The output files are written into the clone; compare the printed numbers with the report.
'''),
 code(r'''
def fetch(*dirs):
    subprocess.run(['git', 'sparse-checkout', 'add', *dirs], check=True)
def show(cmd):
    p = subprocess.run([sys.executable, *cmd], cwd=DW, capture_output=True, text=True); print(p.stdout[-6000:], p.stderr[-2000:])
# EX1 (7 MB)
fetch('/results/dw/ex1/')
show(['analyze_ex1.py', '../../results/dw/ex1/eval', '../../results/dw/ex1/eval_cfg.json', '/tmp/ex1_summary.json'])
'''),
 code(r'''
# T1 (110 MB; also needs the EX2 runs for its comparison with EX2, about 230 MB)
fetch('/results/dw/t1/', '/results/dw/ex2/eval/')
show(['analyze_t1.py', '192', '2301', '20000', '20270101', '0.9', '4'])
'''),
 code(r'''
# EX2 (230 MB)
fetch('/results/dw/ex2/eval/')
show(['analyze_ex2_eval.py'])
'''),
 code(r'''
# T2a (1.3 GB, several minutes to download)
fetch('/results/dw/t2/')
show(['analyze_t2.py', '192', '2601', '20000', '20270201'])
'''),
]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                     language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
json.dump(nb, open(os.path.join(R, 'colab', 'dw_colab.ipynb'), 'w'), indent=1, ensure_ascii=False)
print('wrote colab/dw_colab.ipynb with', len(cells), 'cells')
