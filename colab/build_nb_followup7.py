# Colab version of Follow-up 7 (no Google Drive): writes out the same code as code/followup3-7 and runs it.
# Run all cells from the top. Results are printed in the notebook.
# The expected values of the quick check are read from results/followup7/s23_stage3_raw.tgz.
import json, os, sys, tarfile
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(R, 'code/followup7')); import ops23
FILES = [('e22_core.py', 'code/e22_core.py'), ('local_rbm.py', 'code/local_rbm.py'), ('big.py', 'code/big.py'),
         ('anydir.py', 'code/followup/anydir.py'), ('s9.py', 'code/followup3/s9.py'), ('s10.py', 'code/followup3/s10.py'),
         ('s11.py', 'code/followup3/s11.py'), ('s12.py', 'code/followup4/s12.py'), ('s16.py', 'code/followup5/s16.py'),
         ('s18.py', 'code/followup6/s18.py'), ('s19.py', 'code/followup6/s19.py'), ('s20rule.py', 'code/followup6/s20rule.py'),
         ('ops23.py', 'code/followup7/ops23.py'), ('planners23.py', 'code/followup7/planners23.py'), ('s24.py', 'code/followup7/s24.py'),
         ('analyze23_s3.py', 'code/followup7/analyze23_s3.py'), ('analyze23_s3b.py', 'code/followup7/analyze23_s3b.py'),
         ('breakeven24.py', 'code/followup7/breakeven24.py')]
AG = ['ELed2', 'PSm_0.0125', 'vi_model']
EXP = {}
with tarfile.open(os.path.join(R, 'results', 'followup7', 's23_stage3_raw.tgz')) as t:
    for q in (0, 1):
        for a in AG:
            e = json.load(t.extractfile(f's23main/n16_r185/block/q{q}_{a}.json'))
            EXP[f'q{q}_{a}'] = [round(e['loss_post'], 12), ops23.total(e['ops_post'], ops23.W1)]

def md(s): return dict(cell_type='markdown', metadata={}, source=s.strip('\n').splitlines(True))
def code(s): return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n').splitlines(True))

cells = [md(r'''
# Follow-up 7: operation-count comparison with standard planners, and count-based variants

The same code as `code/followup7/` (with the networks of `code/followup3/`–`code/followup6/`) in https://github.com/mst-design2020/pbit-local-world-model (Follow-up 7 in the README; technical report `report/report.pdf`, Zenodo DOI [10.5281/zenodo.25604251](https://doi.org/10.5281/zenodo.25604251)). Everything is a software simulation on a CPU (NumPy only); no p-bit hardware is used. No Google Drive is needed.

**What it does.** As in Follow-ups 5–6, an agent moves through a wind maze that changes partway and replans at every step on its own transition table. The network with the corrected stopping rule (`ELed2`) is compared with standard planners on the same table, warm-started at every step: value iteration (`VIj`, `VIgs`), prioritized sweeping (`PSm`), LRTDP (`LRa`) with tolerances 0.05, 0.0125 and 0.003, and RTDP (`RTDP_2/8/32` trials per step). Cost is counted by operation category from the array sizes the code touches (`ops23.py`); W1 counts every operation as one. The planning error is the agent's post-change regret minus that of exact value iteration on its own table (`vi_model`).

**What it runs**
0. Quick check (about 2 CPU minutes): map 185, 16×16, blocked passage, problems 0 and 1, agents `ELed2`, `PSm_0.0125` and `vi_model`; compares each agent's post-change regret and W1 operations with the repository.
1. Recompute the tables of the report from the saved raw results in the repository (seconds): the pre-registered table (s23 stage 3), the post hoc planning-error comparison (Table 2), the count-based variants (s24, Fig. 2) and the break-even energy (Tables 3 and 4).
2. Optional: rerun one held-out map of s23 stage 3 with every method (16×16, map 185, blocked passage, 4 problems; about 15 CPU minutes).
'''),
 code(r'''
import os, sys, subprocess, json
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '1'   # needed: multi-threaded BLAS changes the numbers
NPROC = os.cpu_count() or 1
print(NPROC, 'CPU'); import numpy; print('NumPy', numpy.__version__)

def run_all(cmds):
    # run the commands NPROC at a time
    for i in range(0, len(cmds), NPROC):
        ps = [subprocess.Popen(c, stdout=subprocess.DEVNULL) for c in cmds[i:i + NPROC]]
        for p in ps: p.wait()
        bad = [c for c, p in zip(cmds[i:i + NPROC], ps) if p.returncode != 0]
        if bad: raise RuntimeError(bad)
        print('done', i + len(ps), 'of', len(cmds), flush=True)
'''),
 md(r'''
## Code (written out unchanged from the repository)
Comments in the older files are partly in Japanese. `s19.py` runs the episodes and holds the list of agents, `s20rule.py` the stopping rules (`ELed2` = `ELed` with the $\gamma$ fix and the diagonal variance of the gap), `planners23.py` the standard planners, `ops23.py` the operation counting, `s24.py` the count-based variants (`Ra`, `Rs`, `Rall`, `Rall2`, ...) and the assumed energy table, and `analyze23_s3.py`, `analyze23_s3b.py` and `breakeven24.py` the summaries.
''')]
for name, path in FILES:
    cells.append(code('%%writefile ' + name + '\n' + open(os.path.join(R, path)).read()))
cells += [
 md(r'''
## 0. Quick check (about 2 CPU minutes)
Map 185 (held-out), 16×16, blocked passage, problems 0 and 1. Prints each agent's post-change regret and W1 operations next to the repository values (`results/followup7/s23_stage3_raw.tgz`, `s23main/n16_r185/block/q*_*.json`).
'''),
 code('EXP = ' + json.dumps(EXP) + r'''
import ops23
run_all([[sys.executable, 's19.py', '--size', '16', '--maps', '185', '--kinds', 'block', '--agents', 'ELed2,PSm_0.0125,vi_model',
          '--set', json.dumps(dict(nq_main=2, nq_side=1)), '--out', 'fu7/check']])
same = 0
for k, exp in EXP.items():
    e = json.load(open(f'fu7/check/n16_r185/block/{k}.json'))
    got = [round(e['loss_post'], 12), ops23.total(e['ops_post'], ops23.W1)]
    ok = abs(got[0] - exp[0]) < 1e-12 and abs(got[1] - exp[1]) <= 1e-6 * max(1, exp[1]); same += ok
    print(f'{k:15s} regret {got[0]:.9f} W1 {got[1]:.6g} | repository {exp[0]:.9f} {exp[1]:.6g}', 'same' if ok else 'DIFFERENT')
print(same, 'of', len(EXP), 'give the same numbers')
'''),
 md(r'''
## 1. Tables of the report from the saved raw results (seconds)
Downloads `results/followup7/s23_stage3_raw.tgz` (held-out maps 185–196, one run per problem) and `s24_stage0_raw.tgz` (development maps 101–106) and runs the summary scripts.
- **Pre-registered** (`analyze23_s3.py`): share of maps with mean post-change regret at most the target, and the cost ratio of ELed2 to the cheapest standard planner that meets it. In the blocked-passage scenario no method meets the main target 0.0005, so the ratio is defined only without a change.
- **Post hoc** (`analyze23_s3b.py ... sci`): planning error and W1 per method; the report's Table 2 takes the lowest-cost setting with a mean planning error no larger than ELed2's.
- **Count-based variants** (`analyze23_s3b.py` on the s24 runs): planning error and W1 of `Ra`, `Rad`, `Rs`, `Rall`, `Rall2` against ELed2.
- **Break-even energy** (`breakeven24.py`): levels 1 and 2 of the report's Table 3, under the assumed 45 nm table.
'''),
 code(r'''
BASE = 'https://raw.githubusercontent.com/mst-design2020/pbit-local-world-model/main/results/followup7/'
for name, d in (('s23_stage3_raw.tgz', 's23main'), ('s24_stage0_raw.tgz', 's24dev')):
    if not os.path.isdir(d):
        subprocess.run(['wget', '-q', BASE + name], check=True); subprocess.run(['tar', 'xzf', name], check=True)
for size in (16, 24):
    for kind in ('block', 'none'):
        print(f'##### s23 stage 3, pre-registered, {size}x{size}, {kind}', flush=True)
        subprocess.run([sys.executable, 'analyze23_s3.py', 's23main', str(size), kind])
        print(f'##### s23 stage 3, post hoc planning error, {size}x{size}, {kind}', flush=True)
        subprocess.run([sys.executable, 'analyze23_s3b.py', 's23main', str(size), kind, 'sci'])
for size in (24, 16):
    for kind in ('block', 'none'):
        print(f'##### s24 count-based variants, {size}x{size}, {kind}', flush=True)
        subprocess.run([sys.executable, 'analyze23_s3b.py', 's24dev', str(size), kind])
for size in (16, 24):
    for kind in ('block', 'none'):
        print(f'##### break-even energy, {size}x{size}, {kind}', flush=True)
        subprocess.run([sys.executable, 'breakeven24.py', 's23main', str(size), kind])
'''),
 md(r'''
## 2. Optional: one held-out map with every method (about 15 CPU minutes)
Map 185, 16×16, blocked passage, 4 problems, the network (`ELed2`, `S17_d0.025`) and every standard-planner setting, then the post hoc table for this one map. Finished episodes are skipped if the cell is run again. The full stage 3 (12 maps × 2 sizes × 2 scenarios) takes many CPU hours, mostly at 24×24.
'''),
 code(r'''
NET = 'ELed2,S17_d0.025'
STD = 'VIj_0.05,VIj_0.0125,VIj_0.003,VIgs_0.05,VIgs_0.0125,VIgs_0.003,PSm_0.05,PSm_0.0125,PSm_0.003,LRa_0.05,LRa_0.0125,LRa_0.003,RTDP_2,RTDP_8,RTDP_32,vi_model,vi_true'
run_all([[sys.executable, 's19.py', '--size', '16', '--maps', '185', '--kinds', 'block', '--agents', ag, '--set', '{}', '--out', 'fu7/map185'] for ag in (NET, STD)])
subprocess.run([sys.executable, 'analyze23_s3b.py', 'fu7/map185', '16', 'block', 'sci'])
'''),
]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python'),
                                     colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
json.dump(nb, open(os.path.join(R, 'colab/followup7_colab.ipynb'), 'w'), ensure_ascii=False, indent=1)
print(len(cells), 'cells')
