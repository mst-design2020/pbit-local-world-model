# Colab version of Follow-up 3 (no Google Drive): writes out the same code as code/followup3 and runs it. Run all cells from the top.
import json, os
H = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(H, '..', 'code')
def rd(p): return open(p).read()
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
files = [(os.path.join(C, f), f) for f in ['e22_core.py', 'local_rbm.py', 'big.py']] + \
        [(os.path.join(C, 'followup', 'anydir.py'), 'anydir.py')] + \
        [(os.path.join(C, 'followup3', f), f) for f in ['s9.py', 's10.py', 's11.py', 'energy.py', 'summarize_fu3.py']]
S11_SET = '{"mode":"adapt","c":0.5,"stop_rule":"decision","fwd":true,"scale":true,"Kper":1.0,"consist":true,"min_ticks":0}'
S9_SET = '{"n":24,"R":10,"levels":[0.3,0.8,1.5,2.3,3.2,4.2],"methods":["true_vi","vi_full","vi_keep","pbit_sK128","pbit_sK256"]}'
cells = [
    md("""# Follow-up 3: action selection, per-state adaptive annealing and stopping inside a p-bit-style network (Windy-Gridworld-style environment)

The same code as `code/followup3/` in https://github.com/mst-design2020/pbit-local-world-model (Follow-up 3 in the README). Everything is a software simulation on a CPU (NumPy only); no p-bit hardware is used.

**What it runs**
1. Main experiment (per-state adaptive annealing and self-stopping, `s11.py`): 16×16, 24×24 and 32×32 maps; development maps 1–3 and held-out maps 4–6; 15 problems per map, 10 runs each. Compared with value iteration on the same learned transition table.
2. Experiment 2 (shared annealing schedule, `s10.py`): 24×24 maps 1–5.
3. Experiment 1 (sampling planner with many successor states, `s9.py`) and the energy estimate (`energy.py`): 24×24 maps 1–5.

**How to run**: keep the CPU runtime and run all cells from the top. Runs use one process per map and as many processes as there are CPUs. Approximate CPU time: main experiment about 75 minutes, Experiment 2 about 75 minutes, Experiment 1 about 6 minutes (divide by the number of CPUs). Results are printed in the notebook and written under `/content/fu3/`. Random seeds are fixed in the code, so the numbers should match `results/followup3/` up to differences in floating-point libraries.

**Settings**: all values come from the code and the `--set` strings below, which are the same as the ones in the README. Nothing in the method depends on a hand-written list of words or problems."""),
    code("import os, sys, subprocess, json\nfor k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '1'\nNPROC = os.cpu_count() or 1\nprint(NPROC, 'CPU'); import numpy; print('NumPy', numpy.__version__)\n\ndef run_all(cmds):\n    # run the commands NPROC at a time; each prints one JSON line per map\n    for i in range(0, len(cmds), NPROC):\n        ps = [subprocess.Popen(c) for c in cmds[i:i + NPROC]]\n        for p in ps: p.wait()\n        bad = [c for c, p in zip(cmds[i:i + NPROC], ps) if p.returncode != 0]\n        if bad: raise RuntimeError(bad)"),
    md("## Code (written out unchanged from the repository)\nComments in the code are in Japanese, and some file and function names keep words from development (wet, walker, room); they refer to the binary p-bits $w$, rollouts and maps."),
]
cells += [code(f"%%writefile {name}\n" + rd(p)) for p, name in files]
cells += [
    md("## 0. Quick check (a few minutes)\n16×16, map 3, 15 problems × 10 runs. The repository result (`results/followup3/s11_fix_n16_r3/result.json`) is: success 0.813 (network) / 0.820 (value iteration), median 258 update steps, stopped by itself in 100% of problems, action agreement 0.919."),
    code(f"run_all([[sys.executable, 's11.py', '--size', '16', '--rooms', '3', '--nq', '15', '--rep', '10', '--out', 'fu3/check_n16_r3', '--set', {S11_SET!r}]])"),
    md("## 1. Main experiment: per-state adaptive annealing and self-stopping (`s11.py`)\n`fix` = development maps 1–3, `hold` = held-out maps 4–6. The table prints success rate (network / value iteration), the difference in percentage points with a 95% bootstrap interval over problems, action agreement with value iteration, the median number of synchronous update steps before stopping, the share of problems where the network stopped by itself, and the number of value-iteration sweeps."),
    code(f"S11_SET = {S11_SET!r}\ncmds = []\nfor tag, rooms in (('fix', (1, 2, 3)), ('hold', (4, 5, 6))):\n    for n in (16, 24, 32):\n        for r in rooms:\n            cmds.append([sys.executable, 's11.py', '--size', str(n), '--rooms', str(r), '--nq', '15', '--rep', '10', '--out', f'fu3/s11_{{tag}}_n{{n}}_r{{r}}', '--set', S11_SET])\nrun_all(cmds)\nsubprocess.run([sys.executable, 'summarize_fu3.py', 'fu3'])"),
    md("## 2. Experiment 2: shared annealing schedule (`s10.py`, 24×24, maps 1–5)\nTemperature falls geometrically from 0.05 to 0.0005 over 3000 steps, $K=8$, $\\gamma=0.95$."),
    code("cmds = [[sys.executable, 's10.py', '--rooms', str(r), '--nq', '30', '--rep', '20', '--out', f'fu3/settle_uniform_24x24_r{r}'] for r in (1, 2, 3, 4, 5)]\nrun_all(cmds)\nfor r in (1, 2, 3, 4, 5):\n    o = json.load(open(f'fu3/settle_uniform_24x24_r{r}/result.json'))['rooms'][str(r)]\n    print(r, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if not isinstance(v, (list, dict))}, {k: round(v, 3) for k, v in o['success'].items()})"),
    md("## 3. Experiment 1: sampling planner with many successor states (`s9.py`, 24×24, maps 1–5) and the energy estimate\nThe energy estimate multiplies counted operations by published energies per operation; it is not a measurement."),
    code(f"S9_SET = {S9_SET!r}\nrun_all([[sys.executable, 's9.py', '--rooms', '1,2,3,4,5', '--nq', '40', '--rep', '20', '--out', 'fu3/many_outcomes_sampling', '--set', S9_SET]])\nsubprocess.run([sys.executable, 'energy.py', 'fu3/many_outcomes_sampling/result.json'])"),
]
meta = {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}, "colab": {"provenance": []}}
json.dump({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}, open(os.path.join(H, 'followup3_colab.ipynb'), 'w'), ensure_ascii=False, indent=1); print('ok')
