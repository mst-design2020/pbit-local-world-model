# Colab version of Follow-up 5 (no Google Drive): writes out the same code as code/followup3, followup4 and followup5 and runs it.
# Run all cells from the top. Results are printed in the notebook.
# The expected values of the quick check are read from results/followup5/s17_main.tar.gz.
import json, os, tarfile
H = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(H, '..', 'code'); R = os.path.join(H, '..', 'results', 'followup5')
def rd(p): return open(p).read()
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
files = [(os.path.join(C, f), f) for f in ['e22_core.py', 'local_rbm.py', 'big.py']] + \
        [(os.path.join(C, 'followup', 'anydir.py'), 'anydir.py')] + \
        [(os.path.join(C, 'followup3', f), f) for f in ['s9.py', 's10.py', 's11.py']] + \
        [(os.path.join(C, 'followup4', 's12.py'), 's12.py')] + \
        [(os.path.join(C, 'followup5', f), f) for f in ['s16.py', 's17stop.py', 'analyze17.py', 'analyze_size2.py', 'analyze_curve.py']]
MAIN_AGENTS = 'cur_B,cur_q_B,res_B,res_q_B,res_qb_B,e01_q_B,clock,vi'
CURVE_AGENTS = 'cur_q_B1C1_D8,e01_q_B1C1_D8,e003_q_B1C1_D8,res_q_B1C1_D8,res_q_d025_B1C1_D8,res_q_d0125_B1C1_D8,vi'
EXP = {}
with tarfile.open(os.path.join(R, 's17_main.tar.gz')) as t:
    for m in t.getmembers():
        if m.name.startswith('main/n16_r4/none/q1_rep0_') and m.name.endswith('.json'):
            e = json.load(t.extractfile(m)); ag = m.name.split('q1_rep0_')[1][:-5]
            EXP[ag] = [e['ticks_total'], round(sum(x.get('err', 0.0) for x in e['log']), 9)]
assert len(EXP) == 28, len(EXP)
cells = [
    md("""# Follow-up 5: planning while acting in a maze that changes, and stopping on the estimated remaining drift

The same code as `code/followup5/` (with the networks of `code/followup3/` and `code/followup4/`) in https://github.com/mst-design2020/pbit-local-world-model (Follow-up 5 in the README). Everything is a software simulation on a CPU (NumPy only); no p-bit hardware is used. No Google Drive is needed.

**What it does.** A stochastic binary network (the Follow-up 3–4 network) keeps running while an agent moves through a 16×16 wind maze that changes partway (a blocked passage, a gust band, slowly drifting wind, or no change). At each agent step the network runs until its stopping rule fires or a per-step deadline. Stopping rules compared: the per-state value-change test of Follow-up 4 ($\\varepsilon$), and a new test that stops when the estimated remaining drift plus noise of each state's running average is at most $\\delta$ of its value. Also compared: reading the action from the counts or from the values, a carry-over of unused updates to steps where the model changed, fixed budgets, and value iteration.

**What it runs**
0. Quick check (about 4 CPU minutes): map 4, problem 1, no change, the 28 agents of the main run; compares each agent's update count and error with the repository.
1. Part of Experiment 2 (the main run): map 4, problems 1–2, repeat 0, all four kinds of change. About 30 CPU minutes; divide by the number of CPUs. Prints the per-agent table and the pre-set comparisons for this subset only (the full run is maps 4–6, 12 problems, 2 repeats).
2. Optional: Experiment 4 at 16×16 (error–cost curves, maps 4–6, 6 problems, no change). About 1–2 CPU hours.
3. Optional: all tables of the README from the saved results, downloaded from GitHub (seconds).

**Settings**: all values come from the code and the command lines below, the same as in the README. Nothing in the method depends on a hand-written list of words or problems. Random seeds are fixed, so the numbers should match `results/followup5/` up to floating-point library differences."""),
    code("import os, sys, subprocess, json, glob\nfor k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '1'\nNPROC = os.cpu_count() or 1\nprint(NPROC, 'CPU'); import numpy; print('NumPy', numpy.__version__)\n\ndef run_all(cmds):\n    # run the commands NPROC at a time\n    for i in range(0, len(cmds), NPROC):\n        ps = [subprocess.Popen(c, stdout=subprocess.DEVNULL) for c in cmds[i:i + NPROC]]\n        for p in ps: p.wait()\n        bad = [c for c, p in zip(cmds[i:i + NPROC], ps) if p.returncode != 0]\n        if bad: raise RuntimeError(bad)\n        print('done', i + len(ps), 'of', len(cmds), flush=True)"),
    md("## Code (written out unchanged from the repository)\nComments in the Follow-up 3 code are in Japanese. In file and agent names, `room` is a map, `cur` the per-state value-change test with $\\varepsilon=0.3$, `e01`/`e003` the same test with $\\varepsilon=0.1$/$0.03$, `res` the remaining-drift test ($\\delta=0.05$; `d025`, `d0125` are 2.5% and 1.25%), `_q` reading the action from the values, `qb` the carry-over of unused updates, `B1C1`/`B0C0` the checked set and urgency on/off, `D2`/`D8` the deadline $2n$/$8n$, and `clock_q_D` a fixed $D$ updates per step."),
]
cells += [code(f"%%writefile {name}\n" + rd(p)) for p, name in files]
cells += [
    md("## 0. Quick check (about 4 CPU minutes)\nMap 4, problem 1, repeat 0, no change, the 28 agents of the main run. Prints each agent's update count (warm-up included) and summed error next to the repository value (`results/followup5/s17_main.tar.gz`, `main/n16_r4/none/q1_rep0_*.json`)."),
    code(f"EXP = {json.dumps(EXP)}\nMAIN_AGENTS = {MAIN_AGENTS!r}\nrun_all([[sys.executable, 's17stop.py', '--size', '16', '--rooms', '4', '--qfrom', '1', '--nq', '1', '--reps', '1', '--kinds', 'none', '--agents', MAIN_AGENTS, '--out', 'fu5/check']])\nsame = 0\nfor ag, (tt, err) in sorted(EXP.items()):\n    e = json.load(open(f'fu5/check/n16_r4/none/q1_rep0_{{ag}}.json'))\n    got = [e['ticks_total'], round(sum(x.get('err', 0.0) for x in e['log']), 9)]\n    ok = abs(got[0] - tt) == 0 and abs(got[1] - err) <= 1e-7 * max(1.0, abs(err)); same += ok\n    print(f'{{ag:22s}} this run {{got}}  repository {{[tt, err]}}', '' if ok else '  DIFFERENT')\nprint(same, 'of', len(EXP), 'agents match')"),
    md("## 1. Part of Experiment 2: map 4, problems 1–2, all kinds of change\nThe table lists, per agent and kind of change, the mean need-weighted error before the change (`pre`), at the step where the model changed (`f0`) and the next 3 steps, the update count with warm-up (`tt`), the warm-up (`warm`), the share of steps cut by the deadline (`dl`), the Bellman residual before the change (`bres`) and the true-world regret (`lt`). The paired comparisons that follow are the pre-set ones of the README, computed on this subset only (4 kinds × 2 problems), so they do not reproduce the decisions."),
    code("cmds = [[sys.executable, 's17stop.py', '--size', '16', '--rooms', '4', '--qfrom', str(q), '--nq', '1', '--reps', '1', '--kinds', k, '--agents', MAIN_AGENTS, '--out', 'fu5/main'] for q in (1, 2) for k in ('none', 'block', 'gust', 'drift')]\nrun_all(cmds)\nsubprocess.run([sys.executable, 'analyze17.py', 'fu5/main', '--floor', '0.000095'])"),
    md("## 2. Optional: Experiment 4 at 16×16 (error–cost curves)\n$\\varepsilon$ = 0.3, 0.1, 0.03 against $\\delta$ = 5%, 2.5%, 1.25%, maps 4–6, problems 1–6, no change, deadline $8n$. The 24×24 half of the experiment takes about 8 times longer and is not included; the script reports it as skipped. Criterion (pre-set): at least 2 of the 3 $\\delta$ points at ≤ 0.9 times the $\\varepsilon$ line's error at the same cost, at both sizes."),
    code(f"CURVE_AGENTS = {CURVE_AGENTS!r}\nrun_all([[sys.executable, 's17stop.py', '--size', '16', '--rooms', str(r), '--qfrom', str(q), '--nq', '1', '--reps', '1', '--kinds', 'none', '--agents', CURVE_AGENTS, '--out', 'fu5/curve'] for r in (4, 5, 6) for q in range(1, 7)])\nsubprocess.run([sys.executable, 'analyze_curve.py', 'fu5/curve', 'fu5/curve'])"),
    md("## 3. Optional: every table of the README from the saved results\nDownloads the saved per-episode results from GitHub and prints the tables of Experiments 2–4."),
    code("BRANCH = 'main'\nBASE = f'https://raw.githubusercontent.com/mst-design2020/pbit-local-world-model/{BRANCH}/results/followup5/'\nimport urllib.request, tarfile\nos.makedirs('saved', exist_ok=True)\nfor f in ['s17_main.tar.gz', 's17_size_and_curve.tar.gz']:\n    urllib.request.urlretrieve(BASE + f, 'saved/' + f); tarfile.open('saved/' + f).extractall('saved')\nprint('== Experiment 2 (maps 4-6, 8,064 episodes)'); subprocess.run([sys.executable, 'analyze17.py', 'saved/main', '--floor', '0.000095'])\nprint('== Experiment 3'); subprocess.run([sys.executable, 'analyze_size2.py', 'saved/main', 'saved/size'])\nprint('== Experiment 4'); subprocess.run([sys.executable, 'analyze_curve.py', 'saved/main', 'saved/size'])"),
]
meta = {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}, "colab": {"provenance": []}}
json.dump({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}, open(os.path.join(H, 'followup5_colab.ipynb'), 'w'), ensure_ascii=False, indent=1); print('ok')
