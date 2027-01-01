# ★段0 の実行の一覧（計画 v0.4 §4・§7）。python3 run_plan.py <段階> で、その段階のコマンドを1行ずつ出す。
# 段階：dev1（開発用マップ 0〜3、H_b の規則）、dev2 hb=…（段0-2 の形選び）、confirm hb=…（確かめのマップ 101〜106）
import sys
DEV = [0, 1, 2, 3]; CONF = [101, 102, 103, 104, 105, 106]; SEEDS = [1, 2, 3]
MAIN01 = ['L0', 'L0s', 'L1', 'L1_128', 'L1c', 'L1c1', 'L1a', 'L2', 'L2_128', 'L3']
FORMS = ['A', 'Ap', 'B', 'Bp', 'C', 'C1', 'C4', 'D1', 'D2', 'D4', 'MLP']   # C2 は C1 と同じ形なので外す
def lad(m, t, w, r, out): return f'cd code/star && python3 ladder.py {m} {t} {w} {r} ../../results/star/{out}/ladder'
def tam(m, t, f, out, extra=''): return f'cd code/star && python3 tama_forms.py {m} {t} {f} ../../results/star/{out}/tama {extra}'.rstrip()
stage = sys.argv[1]; HBARG = sys.argv[2] if len(sys.argv) > 2 else 'hb=128'; cmds = []
if stage == 'dev1':        # H_b の規則：L1・L2 の 512 が 128 より前向きで 2 ポイント以上よいか（決定的な迷路）
    for m in DEV:
        for r in ['L1_128', 'L1_512', 'L2_128', 'L2_512']: cmds.append(lad(m, 1, 'det', r, 'dev1'))
elif stage == 'dev2':      # 段0-2 の形選び（H_b は dev1 の規則で決めた値、引数 hb=…）
    for m in DEV:
        for f in FORMS: cmds.append(tam(m, 1, f, 'dev2', HBARG if f != 'MLP' else ''))
elif stage == 'confirm':
    heavy = []
    for m in CONF:
        for t in SEEDS:
            for f in FORMS: (heavy if f == 'A' else cmds).append(tam(m, t, f, 'confirm', (('pt=1 ' if (f == 'A' and t == 1) else '') + (HBARG if f != 'MLP' else '')).strip()))
            for w in ['det', 'slip']:
                for r in MAIN01: cmds.append(lad(m, t, w, r, 'confirm'))
        for w in ['det', 'slip']:
            for r in ['L1_512', 'L2_512']: cmds.append(lad(m, 1, w, r, 'confirm'))
        for r in ['L1f', 'L1fc', 'L2f', 'L2fc']: heavy.append(lad(m, 1, 'det', r, 'confirm'))
    cmds = heavy + cmds        # 重いものを先に
print('\n'.join(cmds))
