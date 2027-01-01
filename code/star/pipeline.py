# ★段0 を、凍結した規則のとおり順に流す（止まっても同じコマンドで続きから）。
# 1) 再現の確かめ（compare_repro.py が ALL OK でなければ止まる）→ 2) dev1 → H_b を規則で決める → 3) dev2 → 形を規則で選ぶ
# → 4) confirm → 5) 集計（analyze.py confirm）を1回。各コマンドは終わると logs/star/done.txt に書き、次からは飛ばす。
import os, sys, subprocess, json, time
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); os.chdir(ROOT)
DONE = 'logs/star/done.txt'; os.makedirs('logs/star/jobs', exist_ok=True)
ENV = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'); ENV.pop('STAR_SMOKE', None)


def log(*a):
    print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


def done_set():
    return set(open(DONE).read().splitlines()) if os.path.exists(DONE) else set()


def run_one(cmd):
    name = cmd.split('&&')[1].strip().replace(' ', '_').replace('/', '_')[:150]
    r = subprocess.run(['bash', '-c', cmd], cwd=ROOT, env=ENV, stdout=open(f'logs/star/jobs/{name}.log', 'w'), stderr=subprocess.STDOUT)
    if r.returncode == 0:
        with open(DONE, 'a') as f: f.write(cmd + '\n')
    else:
        log('失敗', r.returncode, cmd)
    return r.returncode


def run_all(cmds, workers=4):
    todo = [c for c in cmds if c not in done_set()]; log(f'{len(todo)} / {len(cmds)} 本を流す')
    with ThreadPoolExecutor(workers) as ex:
        codes = list(ex.map(run_one, todo))
    bad = [c for c, r in zip(todo, codes) if r != 0]
    if bad: log('失敗したコマンドがあるので止める', len(bad)); sys.exit(1)


def plan(stage, hb=None):
    a = ['python3', 'code/star/run_plan.py', stage] + ([f'hb={hb}'] if hb else [])
    return subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip().splitlines()


def analyze(stage):
    subprocess.run(['python3', 'code/star/analyze.py', stage], check=True, env=ENV, stdout=open(f'logs/star/analysis_{stage}.log', 'w'))
    return json.load(open(f'results/star/analysis_{stage}.json'))


if __name__ == '__main__':
    if os.path.exists('logs/star/FINISHED'): log('もう終わっている'); sys.exit(0)
    need = ['results/star/repro/tama_forms/A_params_seed1.npz', 'results/star/repro/tama_sweeps1000/seed1.json'] + \
        [f'results/star/repro/tama/seed{s}.json' for s in (1, 2, 3)] + [f'results/star/repro/step1/seed{s}.json' for s in (1, 2, 3)] + \
        [f'results/star/repro/step2/seed{s}.json' for s in (0, 1, 2, 3)]
    miss = [f for f in need if not os.path.exists(f)]
    if miss: log('再現の確かめがまだ終わっていない', miss); sys.exit(3)
    r = subprocess.run(['python3', 'code/star/compare_repro.py'], capture_output=True, text=True)
    open('logs/star/compare_repro.txt', 'w').write(r.stdout); log('再現の確かめ', r.stdout.strip().splitlines()[-1])
    if 'ALL OK' not in r.stdout: sys.exit(2)
    run_all(plan('dev1')); hb = analyze('dev1')['hb_choice']; log('H_b', hb)
    run_all(plan('dev2', hb)); sel = analyze('dev2')['selected_form']; log('選んだ形', sel)
    if not os.path.exists('logs/star/OSF_OK'):   # 確かめのマップは OSF の事前登録の後（本人が登録したら印を置く）
        log('確かめのマップの前で止める：OSF 登録待ち（logs/star/OSF_OK）'); sys.exit(4)
    run_all(plan('confirm', hb)); res = analyze('confirm'); log('段0-2 通過', res.get('stage0_2', {}).get('pass'))
    open('logs/star/FINISHED', 'w').write(time.strftime('%Y-%m-%d %H:%M:%S'))
