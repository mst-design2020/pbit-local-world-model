# Colab版（Driveなし）：クラウドで流したコードをそのまま書き出す。上から全部実行。
import json, os
H = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(H, '..', 'code'); FU = os.path.join(C, 'followup')
def rd(p): return open(p).read()
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
files = [(os.path.join(C, f), f) for f in ['e22_core.py', 'local_rbm.py', 'big.py']] + \
        [(os.path.join(FU, f), f) for f in ['anydir.py', 'pt.py', 'evalpt.py', 'tama.py']]
cells = [md("""# 迷路の続き：同じp-bitのネットワークで前向きにも逆向きにも答える／一緒に滑る玉

**中身**（クラウドで流したものと同じコード）
1. 1段目：滑らない迷路で、1つのネットワークが前向き（次）・逆向き（元の速さ・手）に答えられるか（anydir.py、部屋1〜3）
2. 2段目：押しが25%効かない迷路（slip=0.25）。答える時に温度の入れ替えを使った測り直し（evalpt.py）
3. 玉3個が一緒に滑る世界（tama.py、部屋1〜3、学びの揺らし60回）

**流し方**：CPUのまま上から全部実行（全部で数時間）。結果はノートの出力と /content の下に出ます。"""),
         code("import os\nfor k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[k] = '1'\nSEEDS = [1, 2, 3]\nprint(os.cpu_count(), 'CPU')")]
cells += [code(f"%%writefile {name}\n" + rd(p)) for p, name in files]
cells += [md("## 1段目（滑らない迷路）"),
          code("import subprocess, sys\nps = [subprocess.Popen([sys.executable, 'anydir.py', str(s), 'step1', 'lateral=1', 'start=mf']) for s in SEEDS]\nfor p in ps: p.wait()\nimport json\nfor s in SEEDS: print(s, {q: {k: round(v['top'], 3) for k, v in d.items()} for q, d in json.load(open(f'step1/seed{s}.json'))['q'].items()})"),
          md("## 2段目（押しが25%効かない迷路）＋温度の入れ替えでの測り直し"),
          code("ps = [subprocess.Popen([sys.executable, 'anydir.py', str(s), 'step2', 'lateral=1', 'start=mf', 'slip=0.25']) for s in SEEDS]\nfor p in ps: p.wait()\nps = [subprocess.Popen([sys.executable, 'evalpt.py', str(s)]) for s in SEEDS]\nfor p in ps: p.wait()"),
          md("## 一緒に滑る玉3個の世界"),
          code("ps = [subprocess.Popen([sys.executable, 'tama.py', str(s), 'main', 'K=60']) for s in SEEDS]\nfor p in ps: p.wait()\nfor s in SEEDS: print(s, json.load(open(f'main/seed{s}.json'))['summary'])")]
meta = {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}, "colab": {"provenance": []}}
json.dump({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 0}, open(os.path.join(H, 's4_s5_colab.ipynb'), 'w'), ensure_ascii=False, indent=1); print('ok')
