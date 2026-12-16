# Colab版（公平な比べ）を作る：code/ の中身をそのまま書き出すので、クラウドで流したコードと同じ。
import json, os
H = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(H, '..', 'code')
def rd(p): return open(os.path.join(C, p)).read()
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
files = ['e22_core.py', 'local_rbm.py', 'big.py', 'chain.py', 'fair_run.py']
cells = [md("""# p-bitのネットワークのつながり：公平な比べ（査読を受けた追加の試験）

**何をするか**：8×8の部屋4つ×2万歩で学び、学び直さずに初めての 8×8・16×16・32×32 の部屋で迷路を解く。次を同じデータ・同じ問題で比べる。
- p-bitのネットワークのつながり（K=0：揺らし続けた極限の平均で学ぶ）
- 普通のAI（1つのネットワークで4組を同時に）
- 普通のAIのつながり（1組ずつ。順番はp-bitと同じやり方で自分で選ぶ）
- 普通のAIで81通りを一度に選ぶ形
- 計画の比べ相手：覚えた表の一番ありそうな行き先だけを使う最短経路探し（BFS）

**流し方**：CPUのまま上から全部実行。部屋の数と大きさは下で選べます（32×32は1部屋1時間ほどかかります）。結果は /content/results_fair。"""),
         code("import os\nfor k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '1'\nSEEDS = list(range(1, 21))   # 部屋の種（本番は1〜20）\nSIZES = [8, 16]              # 32 も足せます（とても時間がかかる）\nOUT = '/content/results_fair'; print(os.cpu_count(), 'CPU')")]
cells += [code(f"%%writefile {f}\n" + rd(f)) for f in files]
cells += [code("""import subprocess, sys, time
jobs = [(s, n) for n in SIZES for s in SEEDS]; PAR = max(1, os.cpu_count() or 1); running = {}; t0 = time.time()
while jobs or running:
    while jobs and len(running) < PAR:
        j = jobs.pop(0)
        if os.path.exists(f'{OUT}/seed{j[0]}_n{j[1]}.json'): continue
        running[j] = subprocess.Popen([sys.executable, 'fair_run.py', str(j[0]), str(j[1]), OUT])
    time.sleep(20)
    for j, p in list(running.items()):
        if p.poll() is not None: print(j, '終わり', f'{(time.time()-t0)/60:.0f}分', flush=True); del running[j]
print('全部終わりました')"""),
          code("""import json, glob
for n in SIZES:
    T, N = {}, {}
    for f in glob.glob(f'{OUT}/seed*_n{n}.json'):
        d = json.load(open(f))
        for k, v in d['methods'].items(): T[k] = T.get(k, 0) + sum(r['ok'] for r in v); N[k] = N.get(k, 0) + len(v)
    print(f'{n}×{n}', {k: f'{T[k]}/{N[k]}' for k in sorted(T)})""")]
meta = {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}, "colab": {"provenance": []}}
json.dump({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}, open(os.path.join(H, 's3_nb_fair.ipynb'), 'w'), ensure_ascii=False, indent=1); print('ok')
