# Colab version of Follow-up 6 (no Google Drive): writes out the same code as code/followup3-6 and runs it.
# Run all cells from the top. Results are printed in the notebook.
# The expected values of the quick check are read from results/followup6/s22_main_raw.tgz.
import json, os, tarfile
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
FILES = [('e22_core.py', 'code/e22_core.py'), ('local_rbm.py', 'code/local_rbm.py'), ('big.py', 'code/big.py'),
         ('anydir.py', 'code/followup/anydir.py'), ('s9.py', 'code/followup3/s9.py'), ('s10.py', 'code/followup3/s10.py'),
         ('s11.py', 'code/followup3/s11.py'), ('s12.py', 'code/followup4/s12.py'), ('s16.py', 'code/followup5/s16.py'),
         ('s18.py', 'code/followup6/s18.py'), ('s19.py', 'code/followup6/s19.py'), ('s20rule.py', 'code/followup6/s20rule.py'),
         ('analyze20.py', 'code/followup6/analyze20.py')]
AG = ['S17_d0.025', 'S17_d0.05', 'ELed', 'vi_model', 'vi_true']
EXP = {}
with tarfile.open(os.path.join(R, 'results', 'followup6', 's22_main_raw.tgz')) as t:
    for a in AG:
        e = json.load(t.extractfile(f's22main/n16_r173/block/q0_{a}.json'))
        EXP[a] = [e['updates_post'], e['ticks_post'], round(e['loss_post'], 9)]

def md(s): return dict(cell_type='markdown', metadata={}, source=s.strip('\n').splitlines(True))
def code(s): return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n').splitlines(True))

cells = [md(r'''
# Follow-up 6: stopping computation when the network's own estimate of its action-selection loss stops moving

The same code as `code/followup6/` (with the networks of `code/followup3/`–`code/followup5/`) in https://github.com/mst-design2020/pbit-local-world-model (Follow-up 6 in the README). Everything is a software simulation on a CPU (NumPy only); no p-bit hardware is used. No Google Drive is needed.

**What it does.** As in Follow-up 5, a stochastic binary network keeps running while an agent moves through a wind maze that changes partway (here: a 3×3 blocked passage, a weak change that does not change the best action, or no change). At each agent step the network runs until its stopping rule fires or a per-step deadline. The pre-registered main comparison (Experiment s22) is between
- `S17_d0.025`: the Follow-up 5 rule (stop when each visited state's estimated remaining drift plus noise is at most $\delta=2.5\%$ of its value), and
- `ELed`: stop when an occupancy-weighted estimate of the expected loss of the current choice (a pairwise normal-approximation expected improvement of the highest-mean other action over the chosen one) has stopped moving over a window of $\tau_0$ updates. It is a heuristic (stabilization of the estimate, not a convergence guarantee); it uses no per-state threshold $\delta$ and no visited-set cut-off, and it updates every state at every tick.

`S17_d0.05` ($\delta=5\%$), value iteration on the agent's own model (`vi_model`) and on the true world (`vi_true`) are references.

**What it runs**
0. Quick check (about 2–3 CPU minutes): map 173, 16×16, blocked passage, problem 0, the five agents; compares each agent's update count, tick count and loss after the change with the repository.
1. Experiment s22 at 16×16 (all 12 maps 173–184, blocked passage ×2 runs, weak change, no change). About 1.5–2 CPU hours; divide by the number of CPUs. Prints the decision table; the 16×16 rows are the same numbers as `results/followup6/s22_main_summary.txt` (the 24×24 part takes about 20 CPU hours and is not included).
2. Recompute every decision table of s20, s21 and s22 from the saved raw results in the repository (seconds).
'''),
 code(r'''
import os, sys, subprocess, json, glob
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
Comments in the older files are partly in Japanese. `s19.py` runs the episodes, `s20rule.py` holds the expected-loss stopping rule (`ei_stop`), `analyze20.py` makes the map-level bootstrap tables. In agent names, `S17_d0.025` is the Follow-up 5 rule with $\delta=2.5\%$, `ELed` the expected-loss rule (window $\tau_0$, residual propagated downstream, action read from the corrected values), `ELs` the simplest form of it (nothing propagated, action read from the averages; failed in s21), `ELp` the s20 main form (window widened to the rollout length).
''')]
for name, path in FILES:
    cells.append(code('%%writefile ' + name + '\n' + open(os.path.join(R, path)).read()))
cells += [
 md(r'''
## 0. Quick check (about 2–3 CPU minutes)
Map 173, 16×16, blocked passage, problem 0, first run. Prints each agent's p-bit updates after the change, ticks after the change and loss after the change next to the repository values (`results/followup6/s22_main_raw.tgz`, `s22main/n16_r173/block/q0_*.json`).
'''),
 code('EXP = ' + json.dumps(EXP) + r'''
AGENTS = 'S17_d0.025,S17_d0.05,ELed,vi_model,vi_true'
run_all([[sys.executable, 's19.py', '--size', '16', '--maps', '173', '--kinds', 'block', '--agents', AGENTS,
          '--set', json.dumps(dict(nq_main=1, nq_side=1, s20_reps=1)), '--out', 'fu6/check']])
same = 0
for ag, exp in EXP.items():
    e = json.load(open(f'fu6/check/n16_r173/block/q0_{ag}.json'))
    got = [e['updates_post'], e['ticks_post'], round(e['loss_post'], 9)]
    ok = got[:2] == exp[:2] and abs(got[2] - exp[2]) < 1e-9; same += ok
    print(f'{ag:11s} updates {got[0]:>7d} ticks {got[1]:>5d} loss {got[2]:.9f} | repository {exp[0]:>7d} {exp[1]:>5d} {exp[2]:.9f}', 'same' if ok else 'DIFFERENT')
print(same, 'of', len(EXP), 'agents give the same numbers')
'''),
 md(r'''
## 1. Experiment s22 at 16×16 (about 1.5–2 CPU hours)
All 12 maps (173–184): blocked passage (4 problems × 2 runs with different seeds), weak change and no change (2 problems each). The pre-set main line (written before the run, `plans/PLAN_S22_ja.md`): on the blocked passage, the one-sided 95% upper bound of the update ratio ELed/S17 (percentile bootstrap over the 12 maps, 2000 resamples) is below 0.9 **and** the upper bound of the loss difference ELed − S17 is at most 0.0005 (an absolute margin; it is larger than S17's own loss, so it is lenient in relative terms — see the README). Finished episodes are skipped if the cell is run again.
'''),
 code(r'''
cmds = [[sys.executable, 's19.py', '--size', '16', '--maps', str(m), '--kinds', k, '--agents', AGENTS,
         '--set', json.dumps(dict(s20_reps=2, s20_reps_side=1)), '--out', 'fu6/s22'] for k in ('block', 'none', 'mild') for m in range(173, 185)]
run_all(cmds)
subprocess.run([sys.executable, 'analyze20.py', 'fu6/s22', '173', '184', 'ELed'])
'''),
 md(r'''
## 2. All decision tables from the saved raw results (seconds)
Downloads `results/followup6/s20_main_raw.tgz`, `s21_main_raw.tgz` and `s22_main_raw.tgz` and runs the same analysis. s20 (maps 149–160) had `ELp` as its main agent, s21 (161–172) the simplest form `ELs` (failed at 16×16: the loss was worse on 10 of 12 maps), and s22 (173–184) `ELed`. Each line: update ratio to S17 with its upper bound, tick ratio, loss of the agent and of S17, loss difference with its upper bound, maps where the agent was worse/better with a one-sided sign test, CPU seconds (stopping-rule computation / sampling, then S17's total), share of steps cut by the deadline (agent / S17).
'''),
 code(r'''
BASE = 'https://raw.githubusercontent.com/mst-design2020/pbit-local-world-model/main/results/followup6/'
for name, lo, hi, main in (('s20', 149, 160, 'ELp'), ('s21', 161, 172, 'ELs'), ('s22', 173, 184, 'ELed')):
    if not os.path.isdir(f'{name}main'):
        subprocess.run(['wget', '-q', BASE + f'{name}_main_raw.tgz'], check=True); subprocess.run(['tar', 'xzf', f'{name}_main_raw.tgz'], check=True)
    print(f'===== {name} (maps {lo}-{hi}, main agent {main})', flush=True)
    subprocess.run([sys.executable, 'analyze20.py', f'{name}main', str(lo), str(hi), main])
'''),
]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python'),
                                     colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
json.dump(nb, open(os.path.join(R, 'colab/followup6_colab.ipynb'), 'w'), ensure_ascii=False, indent=1)
print(len(cells), 'cells')
