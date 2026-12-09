# Figure for Follow-up 4: on held-out maps 7-9, share of problems where the stopping rule failed
# (stopped too early: exact success < value iteration - tol, or never stopped before the cap), per map size.
# Reads results/followup4/s15_heldout. Writes figures/fu4_failures_{en,ja}.png.
import json, glob, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..')
D = os.path.join(ROOT, 'results', 'followup4', 's15_heldout'); OUT = os.path.join(ROOT, 'figures')
SIZES = [16, 24, 32]; TOL = 0.01
RULES = [('fixed_1024', '#f47230', 's'), ('ours', '#00b894', '^'), ('local_0.3', '#257de0', 'o')]
TX = dict(
    en=dict(fixed_1024='fixed budget 1,024 steps (tuned on 16×16)', ours='Follow-up 3 rule', **{'local_0.3': 'per-state settling, ε = 0.3'},
            title='Share of problems where the stop failed (held-out maps 7–9, 90 problems per size)',
            y='stopped too early or never stopped (%)', x='map size',
            note='"Too early": exact success of the policy at the stop more than 0.01 below value iteration on the same learned model. CPU simulation.'),
    ja=dict(fixed_1024='固定ステップ数 1024（16×16で調整）', ours='続き3の停止規則', **{'local_0.3': '状態ごとの収束判定 ε = 0.3'},
            title='停止に失敗した問題の割合（未使用のマップ7〜9、サイズごとに90問題）',
            y='早すぎた停止＋止まらなかった（%）', x='マップの大きさ',
            note='「早すぎ」＝停止時の方策の厳密な成功率が、同じ学習済みモデルでの値反復より0.01以上低い。CPU上の模擬。'))
INK, INK2, GRID = '#1f1f1f', '#5c5c5c', '#e6e6e6'

def shares():
    out = {r: [] for r, _, _ in RULES}
    for n in SIZES:
        P = [json.load(open(f)) for f in glob.glob(os.path.join(D, f'n{n}_r*', 'q*.json'))]
        for r, _, _ in RULES:
            bad = sum(p['rules'][r]['nonstop'] or p['rules'][r]['succ'] < p['vi'] - TOL for p in P)
            out[r].append(100.0 * bad / len(P))
    return out

def draw(lang, S):
    t = TX[lang]
    plt.rcParams['font.family'] = ['IPAGothic', 'DejaVu Sans'] if lang == 'ja' else ['DejaVu Sans']
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=150)
    xs = range(len(SIZES))
    for r, col, mk in RULES:
        ys = S[r]
        ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=8, markeredgecolor='white', markeredgewidth=1.5, zorder=3)
        for i, (x, y) in enumerate(zip(xs, ys)):
            others = [S[o][i] for o, _, _ in RULES if o != r]
            below = any(0 < o - y < 5 for o in others)   # a close series just above: put this label under the point
            ax.text(x, y - 1.8 if below else y + 1.6, f'{y:.0f}', ha='center', va='top' if below else 'bottom', fontsize=9, color=INK)
        ax.text(len(SIZES) - 1 + 0.12, ys[-1], t[r], va='center', fontsize=9, color=INK)
    ax.set_xticks(list(xs)); ax.set_xticklabels([f'{n}×{n}' for n in SIZES])
    ax.set_xlim(-0.3, len(SIZES) - 1 + 1.6); ax.set_ylim(0, 55)
    ax.set_ylabel(t['y'], color=INK2, fontsize=9); ax.set_xlabel(t['x'], color=INK2, fontsize=9)
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'): ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_title(t['title'], fontsize=11, color=INK, loc='left')
    fig.text(0.01, 0.01, t['note'], fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(OUT, exist_ok=True); p = os.path.join(OUT, f'fu4_failures_{lang}.png'); fig.savefig(p); plt.close(fig); print(p)

if __name__ == '__main__':
    S = shares(); print(S)
    for lang in ('en', 'ja'): draw(lang, S)
