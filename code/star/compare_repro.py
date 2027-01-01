# 再現の確かめ（計画 v0.4 §3a）：元のコードで流し直した結果（results/star/repro）と保存してある結果を比べ、合否を出す。
#  ・最初の迷路（fair）・s4 段1・段2：順番は完全一致、値は ±0.005。
#  ・s5 段(1)（学習から流し直し）：種ごとの差がマップ間のばらつき（保存値の種の間の標準偏差）以内で合格、±0.005 は記録だけ。
#  ・s5 段(2)（保存した重みを読み込んで 1000回）：±0.005。
#  ・新しいコード：L3・A の重みが保存した重みと完全一致、L0s の順番が fair と一致。
import json, glob, os, numpy as np
R = 'results/star/repro'; TOL = 0.005; rows = []; ok_all = True
def chk(name, a, b, tol=TOL, record_only=False):
    global ok_all
    d = abs(a - b); ok = d <= tol + 1e-12
    if not record_only: ok_all &= ok
    rows.append(f"{'OK ' if ok else ('rec' if record_only else 'NG ')} {name}: 保存 {b:.4f} 流し直し {a:.4f} 差 {d:.4f}（許容 {tol:.4f}）")
for f in sorted(glob.glob(f'{R}/fair/*.json')):
    new = json.load(open(f)); old = json.load(open(f.replace(f'{R}/fair', 'results/fair')))
    same = old['order'] == new['order']; ok_all &= same; rows.append(f"{'OK ' if same else 'NG '} fair {os.path.basename(f)} 順番 {old['order']} / {new['order']}")
    for k in old['all_acc']: chk(f"fair {os.path.basename(f)} all_acc.{k}", new['all_acc'][k], old['all_acc'][k])
for step in ['step1', 'step2']:
    for f in sorted(glob.glob(f'{R}/{step}/seed*.json')):
        new = json.load(open(f)); old = json.load(open(f.replace(f'{R}/{step}', f'results/followup/{step}')))
        for q in new['q']:
            for m in new['q'][q]:
                for k in ['tv', 'top']: chk(f"{step} {os.path.basename(f)} {q}.{m}.{k}", new['q'][q][m][k], old['q'][q][m][k])
def tama_cmp(sub, oldsub, spread_rule):
    olds = {os.path.basename(f): json.load(open(f)) for f in glob.glob(f'results/followup/{oldsub}/seed*.json')}
    for f in sorted(glob.glob(f'{R}/{sub}/seed*.json')):
        new = json.load(open(f)); old = olds[os.path.basename(f)]
        for k in old['summary']:
            for m, b in old['summary'][k].items():
                a = new['summary'][k][m]
                if spread_rule:
                    sd = float(np.std([o['summary'][k][m] for o in olds.values()], ddof=1))
                    chk(f"{sub} {os.path.basename(f)} k{k}.{m}", a, b, tol=sd)
                    chk(f"{sub} {os.path.basename(f)} k{k}.{m}", a, b, record_only=True)
                else:
                    chk(f"{sub} {os.path.basename(f)} k{k}.{m}", a, b)
tama_cmp('tama', 'tama', True); tama_cmp('tama_sweeps1000', 'tama_sweeps1000', False)
for f in sorted(glob.glob(f'{R}/ladder/L3_params_seed*_det.npz')):
    s = f.split('seed')[1].split('_')[0]; a = np.load(f); b = np.load(f'results/followup/step1/rbm_seed{s}.npz')
    e = max(float(np.abs(a[k] - b[k]).max()) for k in b); ok_all &= e == 0; rows.append(f"{'OK ' if e == 0 else 'NG '} 新しいコード L3 種{s} の重み 最大差 {e}")
for f in sorted(glob.glob(f'{R}/tama_forms/A_params_seed*.npz')):
    s = f.split('seed')[1].split('.')[0]; a = np.load(f); b = np.load(f'results/followup/tama/pbit_seed{s}.npz')
    e = max(float(np.abs(a[k] - b[k]).max()) for k in b); ok_all &= e == 0; rows.append(f"{'OK ' if e == 0 else 'NG '} 新しいコード A 種{s} の重み 最大差 {e}")
for f in sorted(glob.glob(f'{R}/ladder/L0s_det_m*_repro.json')):
    d = json.load(open(f)); o = json.load(open(f"results/fair/seed{d['seed']}_n8.json"))['order']
    same = d['order'] == o; ok_all &= same; rows.append(f"{'OK ' if same else 'NG '} 新しいコード L0s 種{d['seed']} 順番 {d['order']} / fair {o}")
print('\n'.join(rows)); print('ALL OK' if ok_all else 'SOME NG')
