# Figures for Follow-up 5. Numbers are read from results/followup5/summary_s17_*.txt (written by analyze17.py,
# analyze_size2.py and analyze_curve.py); the first figure is a schematic, not data.
# Writes figures/fu5_{schematic,main,curve,size}_{en,ja}.png.
import os, re
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..')
R = os.path.join(ROOT, 'results', 'followup5'); OUT = os.path.join(ROOT, 'figures')
INK, INK2, GRID = '#1f1f1f', '#5c5c5c', '#e6e6e6'
C_OLD, C_EPS, C_NEW, C_CLK, C_FIX = '#f47230', '#257de0', '#00a884', '#8a8a8a', '#7a5af8'


def style(ax):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8); ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def font(lang):
    plt.rcParams['font.family'] = ['IPAGothic', 'DejaVu Sans'] if lang == 'ja' else ['DejaVu Sans']


# ---------- numbers from the summaries ----------
def main_rows():
    """mean model error before the change and total updates per episode, 'none' course, B and C on, D=8n."""
    txt = open(os.path.join(R, 'summary_s17_main.txt')).read()
    block = txt.split('-- none')[1].split('-- ')[0]
    out = {}
    for name in ['cur_q_B1C1_D8', 'e01_q_B1C1_D8', 'res_q_B1C1_D8', 'clock_q_2', 'clock_q_8']:
        m = re.search(rf'^{name}\s+n=\s*\d+ pre ([\d.]+).*? tt\s+(\d+)', block, re.M)
        out[name] = (float(m.group(1)), int(m.group(2)))
    return out


def curve_rows():
    txt = open(os.path.join(R, 'summary_s17_curve.txt')).read(); out = {}
    for part in txt.split('== ')[1:]:
        size = int(part[:2]); out[size] = {}
        for m in re.finditer(r'^\s+(eps|delta) ([\d.]+)\s+n=\d+ ticks\s+(\d+) err ([\d.]+) cap-hit ([\d.]+)', part, re.M):
            out[size][(m.group(1), float(m.group(2)))] = (int(m.group(3)), float(m.group(4)), float(m.group(5)))
    return out


def size_rows():
    txt = open(os.path.join(R, 'summary_s17_size2.txt')).read(); out = {}
    for part in txt.split('== ')[1:4]:
        size = int(part[:2])
        for m in re.finditer(r'^(\S+)\s+n=\d+ warm median\s+(\d+) \(cap hit ([\d.]+)\)', part, re.M):
            out.setdefault(m.group(1), {})[size] = (int(m.group(2)), float(m.group(3)))
    return out


TX = dict(
    en=dict(
        s_title='Why a short-window test stops too early (schematic, not data)',
        s_y='running average of one state', s_x='network updates', s_lim='value the average is heading to',
        s_m='long average $m$ (what the network reads)', s_ms='shorter average $m_s$ (half the length)',
        s_old='old test: change over the last 20 updates is tiny → "settled"', s_new='new rule: $m_s$ still ahead of $m$ → the lag of $m$ is\n$(m_s-m)\\,G_m/(G_m-G_s)$; stop only when lag + noise $\\leq \\delta m$',
        m_title='Error before the change vs. updates (16×16, maps 4–6, no-change course, 72 episodes each)',
        m_x='network updates per episode (warm-up included)', m_y='need-weighted error in the agent\'s model',
        m_lab={'cur_q_B1C1_D8': 'old rule ε = 0.3', 'e01_q_B1C1_D8': 'old rule ε = 0.1', 'res_q_B1C1_D8': 'new rule δ = 5%',
               'clock_q_2': 'fixed 2n per step', 'clock_q_8': 'fixed 8n per step'},
        c_title='Error–cost curves (maps 4–6, 6 problems × 3 maps, no change)', c_x='network updates per episode (log)', c_y='error',
        c_eps='old rule, ε = 0.3 / 0.1 / 0.03', c_del='new rule, δ = 5 / 2.5 / 1.25%', c_cap='open: some runs hit the cap',
        z_title='Warm-up length before the first step (maps 4–6, 18 problems, median)', z_x='map size', z_y='network updates (median)',
        z_lab={'res_q_B1C1_D8': 'new rule δ = 5%', 'e01_q_B1C1_D8': 'old rule ε = 0.1', 'e01fix_q_B1C1_D8': 'old rule ε = 0.1, fixed γ',
               'cur_B1C1_D8': 'old rule ε = 0.3'},
        z_cap='open marker: at least half of the runs hit the cap (4096 × area/256)',
        note='CPU simulation. Error = expected visits under the model policy × regret of the network\'s action, summed over states.'),
    ja=dict(
        s_title='短い窓の判定が早く止まる理由（模式図。データではありません）',
        s_y='ある状態の移動平均', s_x='ネットワークの更新回数', s_lim='平均が向かっている値',
        s_m='長い平均 $m$（ネットワークが読む値）', s_ms='短い平均 $m_s$（長さは半分）',
        s_old='旧来の判定：直近20更新の変化が小さい →「落ち着いた」', s_new='新しい規則：$m_s$ がまだ $m$ より先 → $m$ の遅れは\n$(m_s-m)\\,G_m/(G_m-G_s)$。遅れ＋雑音 $\\leq \\delta m$ で止める',
        m_title='変化前の誤りと更新回数（16×16、マップ4〜6、変化なしのコース、各72エピソード）',
        m_x='1エピソードの更新回数（ウォームアップ込み）', m_y='エージェントのモデル上の誤り（訪問の重みつき）',
        m_lab={'cur_q_B1C1_D8': '旧来の判定 ε = 0.3', 'e01_q_B1C1_D8': '旧来の判定 ε = 0.1', 'res_q_B1C1_D8': '新しい規則 δ = 5%',
               'clock_q_2': '1歩ごとに固定 2n 回', 'clock_q_8': '1歩ごとに固定 8n 回'},
        c_title='誤りと費用の線（マップ4〜6、6問題×3マップ、変化なし）', c_x='1エピソードの更新回数（対数）', c_y='誤り',
        c_eps='旧来の判定 ε = 0.3 / 0.1 / 0.03', c_del='新しい規則 δ = 5 / 2.5 / 1.25%', c_cap='白抜き：上限に達した回がある',
        z_title='最初の一歩の前のウォームアップの長さ（マップ4〜6、18問題、中央値）', z_x='マップの大きさ', z_y='更新回数（中央値）',
        z_lab={'res_q_B1C1_D8': '新しい規則 δ = 5%', 'e01_q_B1C1_D8': '旧来の判定 ε = 0.1', 'e01fix_q_B1C1_D8': '旧来の判定 ε = 0.1（γ固定）',
               'cur_B1C1_D8': '旧来の判定 ε = 0.3'},
        z_cap='白抜き：半分以上の回が上限（4096×面積/256）に達した',
        note='CPU上の模擬。誤り＝モデルの方策での訪問の期待値×ネットワークの行動の後悔、を状態で足したもの。'))


def fig_schematic(lang):
    t = TX[lang]; font(lang)
    x = np.linspace(0, 1000, 400); lim = 0.30
    m = lim - 0.12 * np.exp(-x / 260) - 0.035 * (1 - np.exp(-x / 900)) * 0 - 0.02 * np.exp(-x / 1200)
    ms = lim - 0.12 * np.exp(-x / 130) - 0.02 * np.exp(-x / 600)
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150); style(ax)
    ax.axhline(lim, color=INK2, lw=1, ls='--'); ax.text(0, lim + 0.003, t['s_lim'], ha='left', va='bottom', fontsize=8, color=INK2)
    ax.plot(x, m, color=C_OLD, lw=2, label=t['s_m']); ax.plot(x, ms, color=C_NEW, lw=2, label=t['s_ms'])
    i = 230; ax.annotate('', xy=(x[i], m[i]), xytext=(x[i - 8], m[i - 8]), arrowprops=dict(arrowstyle='-', color=INK, lw=3))
    ax.annotate(t['s_old'], xy=(x[i], m[i]), xytext=(110, 0.215), fontsize=8, color=INK, bbox=dict(fc='white', ec='none', pad=1), arrowprops=dict(arrowstyle='->', color=INK2))
    ax.annotate('', xy=(x[i], ms[i]), xytext=(x[i], m[i]), arrowprops=dict(arrowstyle='<->', color=C_NEW, lw=1.5))
    ax.text(x[i] + 25, (ms[i] + m[i]) / 2 - 0.006, t['s_new'], fontsize=8, color=INK, va='top')
    ax.set_xlabel(t['s_x'], fontsize=9, color=INK2); ax.set_ylabel(t['s_y'], fontsize=9, color=INK2)
    ax.set_ylim(0.17, 0.315); ax.set_yticks([]); ax.legend(frameon=False, fontsize=8, loc='lower right', bbox_to_anchor=(1.0, 0.0))
    ax.set_title(t['s_title'], fontsize=10.5, loc='left', color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f'fu5_schematic_{lang}.png')); plt.close(fig)


def fig_main(lang):
    t = TX[lang]; font(lang); d = main_rows()
    col = {'cur_q_B1C1_D8': C_OLD, 'e01_q_B1C1_D8': C_EPS, 'res_q_B1C1_D8': C_NEW, 'clock_q_2': C_CLK, 'clock_q_8': C_CLK}
    mk = {'cur_q_B1C1_D8': 'o', 'e01_q_B1C1_D8': 'o', 'res_q_B1C1_D8': 'D', 'clock_q_2': 's', 'clock_q_8': 's'}
    off = {'cur_q_B1C1_D8': (12, 4), 'e01_q_B1C1_D8': (10, 6), 'res_q_B1C1_D8': (-12, -16), 'clock_q_2': (10, 4), 'clock_q_8': (10, 4)}
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150); style(ax)
    for k, (err, tt) in d.items():
        ax.scatter([tt], [err * 1000], s=70, color=col[k], marker=mk[k], edgecolor='white', lw=1.5, zorder=3)
        ax.annotate(t['m_lab'][k], (tt, err * 1000), xytext=off[k], textcoords='offset points', fontsize=8, color=INK,
                    ha='right' if off[k][0] < 0 else 'left')
    ax.set_xlim(0, 7000); ax.set_ylim(0, 2.4)
    ax.set_xlabel(t['m_x'], fontsize=9, color=INK2); ax.set_ylabel(t['m_y'] + ' (×10⁻³)', fontsize=9, color=INK2)
    ax.set_title(t['m_title'], fontsize=10, loc='left', color=INK)
    fig.text(0.01, 0.01, t['note'], fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OUT, f'fu5_main_{lang}.png')); plt.close(fig)


def fig_curve(lang):
    t = TX[lang]; font(lang); d = curve_rows()
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8), dpi=150)
    for ax, size in zip(axs, (16, 24)):
        style(ax); r = d[size]
        for kind, col, mk, lab in (('eps', C_EPS, 'o', t['c_eps']), ('delta', C_NEW, 'D', t['c_del'])):
            ks = sorted([k for k in r if k[0] == kind], key=lambda k: r[k][0])
            xs = [r[k][0] for k in ks]; ys = [r[k][1] * 1000 for k in ks]
            ax.plot(xs, ys, color=col, lw=1.6, label=lab, zorder=2)
            for k, xx, yy in zip(ks, xs, ys):
                capped = r[k][2] > 0
                ax.scatter([xx], [yy], s=55, marker=mk, color='white' if capped else col, edgecolor=col, lw=1.6, zorder=3)
        ax.set_xscale('log'); ax.set_title(f'{size}×{size}', fontsize=10, color=INK, loc='left')
        ax.set_xlabel(t['c_x'], fontsize=8.5, color=INK2); ax.set_ylabel(t['c_y'] + ' (×10⁻³)', fontsize=8.5, color=INK2)
        ax.set_ylim(0, None)
    axs[0].legend(frameon=False, fontsize=7.5, loc='upper right')
    fig.suptitle(t['c_title'], fontsize=10.5, x=0.01, ha='left', color=INK)
    fig.text(0.01, 0.01, t['c_cap'] + '　' + t['note'] if lang == 'ja' else t['c_cap'] + '. ' + t['note'], fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94)); fig.savefig(os.path.join(OUT, f'fu5_curve_{lang}.png')); plt.close(fig)


def fig_size(lang):
    t = TX[lang]; font(lang); d = size_rows(); S = [16, 24, 32]
    col = {'res_q_B1C1_D8': C_NEW, 'e01_q_B1C1_D8': C_EPS, 'e01fix_q_B1C1_D8': C_FIX, 'cur_B1C1_D8': C_OLD}
    mk = {'res_q_B1C1_D8': 'D', 'e01_q_B1C1_D8': 'o', 'e01fix_q_B1C1_D8': 's', 'cur_B1C1_D8': 'o'}
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150); style(ax)
    for k in ['e01_q_B1C1_D8', 'e01fix_q_B1C1_D8', 'res_q_B1C1_D8', 'cur_B1C1_D8']:
        ys = [d[k][s][0] for s in S]; cap = [d[k][s][1] >= 0.5 for s in S]
        ax.plot(S, ys, color=col[k], lw=1.6)
        for s, y, c in zip(S, ys, cap):
            ax.scatter([s], [y], s=55, marker=mk[k], color='white' if c else col[k], edgecolor=col[k], lw=1.6, zorder=3)
        ax.text(32.6, ys[-1], t['z_lab'][k], va='center', fontsize=8, color=INK)
    ax.set_xticks(S); ax.set_xticklabels([f'{s}×{s}' for s in S]); ax.set_xlim(14, 42)
    ax.set_xlabel(t['z_x'], fontsize=9, color=INK2); ax.set_ylabel(t['z_y'], fontsize=9, color=INK2)
    ax.set_title(t['z_title'], fontsize=10, loc='left', color=INK)
    fig.text(0.01, 0.01, t['z_cap'], fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(OUT, f'fu5_size_{lang}.png')); plt.close(fig)


if __name__ == '__main__':
    for lang in ('en', 'ja'):
        fig_schematic(lang); fig_main(lang); fig_curve(lang); fig_size(lang)
    print(main_rows()); print(size_rows())
