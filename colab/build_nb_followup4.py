# Colab version of Follow-up 4 (no Google Drive): writes out the same code as code/followup3 + code/followup4 and runs it.
# Run all cells from the top. Results are printed in the notebook.
import json, os
H = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(H, '..', 'code'); R = os.path.join(H, '..', 'results', 'followup4')
def rd(p): return open(p).read()
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
files = [(os.path.join(C, f), f) for f in ['e22_core.py', 'local_rbm.py', 'big.py']] + \
        [(os.path.join(C, 'followup', 'anydir.py'), 'anydir.py')] + \
        [(os.path.join(C, 'followup3', f), f) for f in ['s9.py', 's10.py', 's11.py']] + \
        [(os.path.join(C, 'followup4', f), f) for f in ['s12.py', 'summarize_s12.py', 'decide_s12.py', 'decide_s15.py', 'target_check.py']]
HELD = '{"M":1,"rhat":[],"patience":[],"local_eps":[0.3],"target2":[0.1,0.05],"eps":[0.3]}'
S13 = '{"M":1,"rhat":[],"patience":[],"local_eps":[3.0,1.0,0.3,0.1]}'
S14 = '{"M":1,"rhat":[],"patience":[],"local_eps":[0.3],"target2":[0.1,0.05,0.03]}'
# expected stop steps of the quick check, read from the repository results (16x16, map 7, problems 1-5)
keys = ['local_0.3', 'target2_0.1', 'target2_0.05', 'value_0.3', 'ours']
EXP = {q: {k: json.load(open(os.path.join(R, 's15_heldout', 'n16_r7', f'q{q}.json')))['rules'][k]['t'] for k in keys} for q in range(1, 6)}
cells = [
    md("""# Follow-up 4: when should the network stop? Stopping rules compared on the Follow-up 3 network

The same code as `code/followup4/` (and the Follow-up 3 network in `code/followup3/`) in https://github.com/mst-design2020/pbit-local-world-model (Follow-up 4 in the README). Everything is a software simulation on a CPU (NumPy only); no p-bit hardware is used. No Google Drive is needed.

**What it does.** For each problem the Follow-up 3 network runs once without stopping, up to 4,096 synchronous update steps. On that single run we record the step at which each stopping rule would stop and the greedy policy at that step, and compute exactly (from the true transition table) the probability of reaching the goal within the step limit. Rules: fixed step budgets, the textbook value-change test, per-state settling (each state compares its own change with its own value), an accuracy target $\\delta$, and the Follow-up 3 rule.

**What it runs**
0. Quick check (about 1 CPU minute): 16×16, held-out map 7, problems 1–5; compares the stop steps with the repository.
1. Experiment 4, held-out maps 7–9 (16×16, 24×24, 32×32; 30 problems each). About 3.5 CPU hours; divide by the number of CPUs (the free Colab runtime has 2, so about 2 hours). Prints the table and the pre-set criteria A, B, C.
2. Optional: Experiments 2 and 3 on maps 1–6, one size at a time. 16×16 takes about 1 CPU hour, 24×24 about 5 and 32×32 about 12.

Experiment 1 (with split R-hat, 4 networks per problem) is not included here because it takes several times longer; its saved results are in `results/followup4/s12_compare/`.

**Settings**: all values come from the code and the `--set` strings below, the same as in the README. Nothing in the method depends on a hand-written list of words or problems. Random seeds are fixed, so the numbers should match `results/followup4/` up to floating-point library differences."""),
    code("import os, sys, subprocess, json\nfor k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '1'\nNPROC = os.cpu_count() or 1\nprint(NPROC, 'CPU'); import numpy; print('NumPy', numpy.__version__)\n\ndef run_all(cmds):\n    # run the commands NPROC at a time\n    for i in range(0, len(cmds), NPROC):\n        ps = [subprocess.Popen(c, stdout=subprocess.DEVNULL) for c in cmds[i:i + NPROC]]\n        for p in ps: p.wait()\n        bad = [c for c, p in zip(cmds[i:i + NPROC], ps) if p.returncode != 0]\n        if bad: raise RuntimeError(bad)\n        print('done', i + len(ps), 'of', len(cmds), flush=True)"),
    md("## Code (written out unchanged from the repository)\nComments in the Follow-up 3 code are in Japanese. In file and rule names, `ours` is the Follow-up 3 stopping rule, `local_ε` per-state settling, `target2_δ` the accuracy target, `value_ε` the value-change test, `walk` the forward rollouts and `room` a map."),
]
cells += [code(f"%%writefile {name}\n" + rd(p)) for p, name in files]
cells += [
    md("## 0. Quick check (about 1 CPU minute)\n16×16, held-out map 7, problems 1–5. Prints the stop step of each rule next to the repository value (`results/followup4/s15_heldout/n16_r7/`)."),
    code(f"HELD = {HELD!r}\nEXP = {json.dumps(EXP)}\nrun_all([[sys.executable, 's12.py', '--size', '16', '--rooms', '7', '--qfrom', '1', '--qto', '5', '--nq', '30', '--out', 'fu4/check', '--set', HELD]])\nfor q in range(1, 6):\n    p = json.load(open(f'fu4/check/n16_r7/q{{q}}.json'))\n    got = {{k: p['rules'][k]['t'] for k in EXP[str(q)]}}\n    print('problem', q, 'this run', got, '| repository', EXP[str(q)], '| same' if got == EXP[str(q)] else '| DIFFERENT')"),
    md("## 1. Experiment 4: held-out maps 7–9\nCriteria fixed before the original run: (A) the accuracy target is met (90th percentile of the relative error over states ≤ δ) in at least 90% of stopped problems; (B) δ = 0.1 stops in at least 95% of problems; (C) per-state settling with ε = 0.3 never stops in at most 2% of problems and loses at most 0.5 percentage points on average. Columns: mean cost (stop step), share that never stopped, share stopped too early (success more than 0.01 below value iteration), mean loss in points."),
    code("cmds = [[sys.executable, 's12.py', '--size', str(n), '--rooms', str(r), '--nq', '30', '--out', 'fu4/s15_heldout', '--set', HELD] for n in (32, 24, 16) for r in (7, 8, 9)]\nrun_all(cmds)\nsubprocess.run([sys.executable, 'decide_s15.py', 'fu4/s15_heldout'])"),
    md("Full per-rule table (cost, median and maximum stop step, never stopped, stopped too early, mean loss, median waiting after the success level was reached):"),
    code("subprocess.run([sys.executable, 'summarize_s12.py', 'fu4/s15_heldout'])"),
    md("## 2. Optional: Experiments 2 and 3 on maps 1–6\nChoose the size in `SIZE` (16 is the shortest). Experiment 2 lists per-state settling for several ε next to the value-change test; Experiment 3 lists the accuracy target for δ = 0.1, 0.05, 0.03 and checks the actual error against value iteration."),
    code(f"SIZE = 16\nS13 = {S13!r}\nS14 = {S14!r}\nrun_all([[sys.executable, 's12.py', '--size', str(SIZE), '--rooms', str(r), '--nq', '30', '--out', 'fu4/s13_local', '--set', S13] for r in range(1, 7)])\nsubprocess.run([sys.executable, 'summarize_s12.py', 'fu4/s13_local'])\nrun_all([[sys.executable, 's12.py', '--size', str(SIZE), '--rooms', str(r), '--nq', '30', '--out', 'fu4/s14_target', '--set', S14] for r in range(1, 7)])\nsubprocess.run([sys.executable, 'target_check.py', 'fu4/s14_target'])"),
]
meta = {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}, "colab": {"provenance": []}}
json.dump({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}, open(os.path.join(H, 'followup4_colab.ipynb'), 'w'), ensure_ascii=False, indent=1); print('ok')
