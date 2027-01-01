# 再現の確かめ：元のコードで流し直した結果（results/star/repro）と、保存してある結果を比べ、合否を出す。
# 許容：正解率 ±0.5 ポイント（0.005）、全変動距離 ±0.005（計画 §3a、s0_ranges.json の reproduction_check）。
import json, glob, os, sys
R = 'results/star/repro'; TOL = 0.005; rows = []; ok_all = True
def chk(name, a, b):
    global ok_all
    d = abs(a - b); ok = d <= TOL + 1e-12; ok_all &= ok; rows.append(f"{'OK ' if ok else 'NG '} {name}: 保存 {b:.4f} 流し直し {a:.4f} 差 {d:.4f}")
for f in sorted(glob.glob(f'{R}/fair/*.json')):
    new = json.load(open(f)); old = json.load(open(f.replace(f'{R}/fair', 'results/fair')))
    rows.append(f"    fair {os.path.basename(f)} 順番 保存{old['order']} 流し直し{new['order']}"); ok_all &= old['order'] == new['order']
    for k in old['all_acc']: chk(f"fair {os.path.basename(f)} all_acc.{k}", new['all_acc'][k], old['all_acc'][k])
for step in ['step1', 'step2']:
    for f in sorted(glob.glob(f'{R}/{step}/seed*.json')):
        new = json.load(open(f)); old = json.load(open(f.replace(f'{R}/{step}', f'results/followup/{step}')))
        for q in new['q']:
            for m in new['q'][q]:
                for k in ['tv', 'top']: chk(f"{step} {os.path.basename(f)} {q}.{m}.{k}", new['q'][q][m][k], old['q'][q][m][k])
for f in sorted(glob.glob(f'{R}/tama/seed*.json')):
    new = json.load(open(f)); old = json.load(open(f.replace(f'{R}/tama', 'results/followup/tama')))
    for k in old['summary']:
        for m in old['summary'][k] if isinstance(old['summary'][k], dict) else []:
            a, b = new['summary'][k][m], old['summary'][k][m]
            if isinstance(a, (int, float)) and isinstance(b, (int, float)): chk(f"tama {os.path.basename(f)} {k}.{m}", a, b)
print('\n'.join(rows)); print('ALL OK' if ok_all else 'SOME NG')
