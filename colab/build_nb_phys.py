# Colab version of the sMTJ energy line (report/phys; covers the P4b counting step, the energy estimate and the
# post-hoc map). No Google Drive. Reruns the registered counting step on all 24 counting seeds (which also re-runs
# the H1 particle filter at N = 128 and checks it against the stored H1 outputs), recomputes the energy from the
# rerun counts, recomputes the post-hoc map, and compares every output with the saved file.
import json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def md(s): return dict(cell_type='markdown', metadata={}, source=s.strip('\n').splitlines(True))
def code(s): return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n').splitlines(True))


cells = [md(r'''
# Modelled energy of stochastic-MTJ p-bit hardware for particle filtering (H1, P4b): reproduction check

Colab companion to the technical report `report/phys/report.pdf` in https://github.com/mst-design2020/pbit-local-world-model. Everything is a software simulation on a CPU (NumPy and Numba) plus a cost model; no device or circuit was built. No Google Drive is needed. Preregistrations: osf.io/87w5x (H1), osf.io/3ymfd (P4b).

**What it runs** (about 5 to 10 minutes on Colab's 2 CPUs)
0. Setup: a partial clone of the repository (code and the small result files).
1. The registered P4b counting step on all 24 counting seeds (101 to 124), with the frozen code. For each seed it re-runs the H1 particle filter at N = 128 and checks that it reproduces the stored H1 loss sums exactly, then runs the sMTJ cell network and counts its events. The rerun counts must equal the saved counts exactly.
2. The energy estimate (10,000 draws over the frozen parameter ranges) from the rerun counts. The median R_E must be 22.07 (5 to 95%: 4.78 to 116.5), as in the report.
3. The post-hoc map (not registered) and its figure, compared with the saved map.

Not covered: the H1 evaluation (about 20 CPU hours) and the P4b selection and confirmation steps (several hours). Their saved outputs are in `results/phys/`.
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
subprocess.run(['git', 'sparse-checkout', 'set', '--no-cone', '/code/phys/', '/results/phys/h1_eval_runs.json',
                '/results/phys/p4a_ranges.json', '/results/phys/p4b_ranges.json', '/results/phys/p4b_lock_N128.json',
                '/results/phys/p4b_confirm_N128.json', '/results/phys/p4b_counts_N128.json',
                '/results/phys/p4b_energy_N128.json', '/results/phys/p4b_map_posthoc.json', '/figures/phys/'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'numba', 'scipy', 'matplotlib'], check=True)
import numpy, numba; print('NumPy', numpy.__version__, 'Numba', numba.__version__, '|', os.cpu_count(), 'CPU')

def saved(path):
    """The saved file at the cloned commit."""
    r = subprocess.run(['git', 'show', 'HEAD:' + path], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)

def run(*args):
    p = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    print(p.stdout[-4000:], p.stderr[-3000:]); p.check_returncode()
'''),
 md(r'''
## 1. Counting step on the 24 counting seeds
`code/phys/p4b_count.py` as registered (4 worker processes). It stops if the H1 particle filter does not reproduce the stored H1 outputs on every seed.
'''),
 code(r'''
import time
t = time.time(); run('code/phys/p4b_count.py', '128'); print(f'{time.time() - t:.0f} s')
new, old = json.load(open('results/phys/p4b_counts_N128.json')), saved('results/phys/p4b_counts_N128.json')
same = {k: new[k] == old[k] for k in old if k != 'rows'}
rows = [all(a[k] == b[k] for k in b) for a, b in zip(new['rows'], old['rows'])]
print('header identical:', same)
print('seeds with identical counts:', sum(rows), 'of', len(old['rows']))
print('H1 PF reproduced on', sum(r['reproduced'] for r in new['rows']), 'of 24 seeds')
print('ALL SAME' if all(same.values()) and all(rows) else 'DIFFERENT')
'''),
 md(r'''
## 2. Energy estimate from the rerun counts
`code/phys/p4b_energy.py` as registered.
'''),
 code(r'''
run('code/phys/p4b_energy.py', '128')
new, old = json.load(open('results/phys/p4b_energy_N128.json')), saved('results/phys/p4b_energy_N128.json')
print('R_E median (5-95%):', new['R_E_primary'])
print('cheapest comparator shares:', new['best_share'])
print('reading:', new['reading'])
keys = [k for k in old if k != 'time']
print('ALL SAME' if all(new[k] == old[k] for k in keys) else
      'DIFFERENT: ' + ', '.join(k for k in keys if new[k] != old[k]))
'''),
 md(r'''
## 3. Post-hoc map (not registered)
`code/phys/p4b_map_posthoc.py`: R_E over device correlation time and a factor on the cell static power, from the same draws.
'''),
 code(r'''
run('code/phys/p4b_map_posthoc.py')
new, old = json.load(open('results/phys/p4b_map_posthoc.json')), saved('results/phys/p4b_map_posthoc.json')
import numpy as np
m1, m0 = np.array(new['median_R_E']), np.array(old['median_R_E'])
print('lowest median on the grid:', round(float(m1.min()), 4))
print('max abs difference from the saved map:', float(np.abs(m1 - m0).max()))
from IPython.display import Image, display
display(Image('figures/phys/p4b_map_posthoc.png', width=640))
'''),
]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                     language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
json.dump(nb, open(os.path.join(R, 'colab', 'phys_colab.ipynb'), 'w'), indent=1, ensure_ascii=False)
print('wrote colab/phys_colab.ipynb with', len(cells), 'cells')
