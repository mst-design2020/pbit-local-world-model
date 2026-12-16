"""続き3の図2枚（日本語・英語）：
 1) 風の部屋（24×24、部屋1の最初の問い）：風の強さ・岩・ネットワークの中で決まった手（矢印）・本物の世界での1回の歩み
 2) 止まるまでの回数：一律の冷やし方で足りた回数と、場所ごとに自分で冷えるネットワークの止まった回数（部屋ごとの中央値）
数は results/followup3 の result.json から読む。"""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import s9, s11
from s9 import WindRoom, build_tables, goal_set, bfs
ROOT = os.path.join(HERE, '..', '..'); FIG = os.path.join(ROOT, 'figures'); RES = os.path.join(ROOT, 'results', 'followup3')
plt.rcParams['font.family'] = ['IPAGothic', 'DejaVu Sans']
INK, INK2, SURF = '#191919', '#666666', '#ffffff'
C1, C2 = '#257de0', '#f47230'          # 系列1（青）・系列2（橙）
WIND = ['#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1', '#519ced']   # 1色の明→暗（外乱の強さの段）
T = {'ja': dict(t1='Windy Gridworld型の環境（24×24）とネットワーク内で決まった方策', wind='外乱の強さ（淡い＝弱い、濃い＝強い）', rock='障害物', goal='ゴール', start='スタート',
               path='真の環境での1回目のエピソード', arrow='矢印＝ネットワークの行動（点＝静止）',
               res=lambda t, ok, a, b, R: f'ネットワークは{t}ステップで自律停止。このエピソードは{"ゴールに到達" if ok else "制限ステップ内に未到達"}。この問題の{R}エピソードでの到達回数：ネットワーク{a}、値反復{b}（マップ1・問題1）',
               t2='停止までの更新ステップ数', x='マップのサイズ', y='更新ステップ数', uni='全状態共通のスケジュールで十分だったステップ数', ad='状態ごとの適応的アニーリング（マップごとの中央値、6マップ）',
               note='共通スケジュール：16・24は十分だった最短、32は6000で十分（3000では不十分）。適応的アニーリングの自律停止率はマップごとに73〜100%（停止しなかった問題は上限8000ステップで集計）', size=lambda n: f'{n}×{n}'),
     'en': dict(t1='Windy-Gridworld-style environment (24×24) and the policy settled in the network', wind='disturbance strength (light = weak, dark = strong)', rock='obstacle', goal='goal', start='start',
               path='first episode in the true environment', arrow='arrows = network action (dot = stay)',
               res=lambda t, ok, a, b, R: f'The network stopped itself after {t} update steps. This episode {"reached the goal" if ok else "did not reach the goal within the step limit"}. Successes over {R} episodes on this problem: network {a}, value iteration {b} (map 1, problem 1)',
               t2='Update steps until stopping', x='map size', y='update steps', uni='shared schedule: steps that were sufficient', ad='per-state adaptive annealing (median per map, 6 maps)',
               note='shared schedule: shortest sufficient for 16 and 24; for 32, 6000 was sufficient (3000 was not). Adaptive annealing stopped by itself in 73–100% of problems per map (others counted at the 8000-step cap)', size=lambda n: f'{n}×{n}')}

def room_figure():
    cfg = dict(s11.CFG); cfg.update(s11.SIZE[24]); J = json.load(open(os.path.join(RES, 's11_fix_n24_r1', 'result.json'))); cfg.update(J['cfg']); pp = J['rooms']['1']['per_problem']
    net = s9.train_nn(cfg, np.random.default_rng(0)); room = WindRoom(1, cfg); Tb = build_tables(room, net, cfg)
    nidx, npr, _ = Tb['nn']; tidx, tpr, _ = Tb['true']
    rng = np.random.default_rng(1 + 7); srng = np.random.default_rng(1 + 99)
    while True:   # eval_room と同じ引き方で最初の問い
        s0 = rng.integers(room.NS); gp = room.cells[rng.integers(room.NS)]; g = goal_set(room, gp)
        if g[s0]: continue
        L = bfs(room, s0, g)
        if L is None or L < cfg['min_L']: continue
        break
    H = int(np.ceil(L * cfg['slack_mult'])) + cfg['slack_add']
    m, pol, ticks, stopped = s11.settle_adapt(nidx, npr, g, cfg, srng, s0)
    walk = [s0]; s = s0; r = np.random.default_rng(1000)   # eval_room の1問目・1回目と同じ乱数
    for t in range(H):
        if g[s]: break
        j = r.choice(tpr.shape[2], p=tpr[s, pol[s]]); s = tidx[s, pol[s], j]; walk.append(s)
    R = 10; return room, g, s0, pol, walk, ticks, bool(g[s]), round(pp['local'][0] * R), round(pp['vi_disc'][0] * R), R

def draw_room(lang, room, g, s0, pol, walk, ticks, ok, na, nb, R):
    tx = T[lang]; n = room.n
    img = np.where(room.obs, -1, room.lev)
    fig, ax = plt.subplots(figsize=(7.2, 8.1), dpi=200); fig.patch.set_facecolor(SURF)
    ax.imshow(np.ma.masked_less(img, 0).T, cmap=ListedColormap(WIND), vmin=0, vmax=5, origin='lower')
    ax.imshow(np.ma.masked_greater_equal(img, 0).T, cmap=ListedColormap(['#4d4d4d']), origin='lower')
    for k, (x, y) in enumerate(room.cells):
        if g[k]: ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc='#00b894', ec=SURF, lw=1.0)); continue
        a = pol[k]; d = s9.ACT[a]
        if a == 0: ax.plot(x, y, 'o', ms=1.6, color=INK2)
        else: ax.annotate('', (x + .32 * d[0], y + .32 * d[1]), (x - .32 * d[0], y - .32 * d[1]), arrowprops=dict(arrowstyle='-|>', lw=.6, color=INK2, mutation_scale=5))
    P = np.array([room.cells[s] for s in walk])
    ax.plot(P[:, 0], P[:, 1], '-', color=C2, lw=1.0, alpha=.8); ax.plot(P[1:, 0], P[1:, 1], 'o', ms=6, mfc=C2, mec=SURF, mew=1.2)
    x0, y0 = room.cells[s0]; ax.plot(x0, y0, 'o', ms=10, mfc=INK, mec=SURF, mew=2)
    ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.set_title(tx['t1'], fontsize=12, color=INK, loc='left', pad=34)
    import textwrap; ax.text(0, 1.01, '\n'.join(textwrap.wrap(tx['res'](ticks, ok, na, nb, R), 44 if lang == 'ja' else 95)), transform=ax.transAxes, fontsize=8.5, color=INK2, va='bottom')
    from matplotlib.patches import Patch; from matplotlib.lines import Line2D
    h = [Patch(fc=WIND[1], label=tx['wind']), Patch(fc='#4d4d4d', label=tx['rock']), Patch(fc='#00b894', label=tx['goal']),
         Line2D([], [], marker='o', ls='', mfc=INK, mec=SURF, ms=9, label=tx['start']), Line2D([], [], color=C2, lw=2, label=tx['path']),
         Line2D([], [], color=INK2, lw=0, marker=r'$\rightarrow$', ms=9, label=tx['arrow'])]
    ax.legend(handles=h, loc='upper center', bbox_to_anchor=(.5, -.01), ncol=2, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f'fu3_wind_room_{lang}.png'), facecolor=SURF, bbox_inches='tight', pad_inches=0.2); plt.close(fig)

def ticks_figure(lang):
    tx = T[lang]; sizes = [16, 24, 32]; uni = {16: 1500, 24: 3000, 32: 6000}
    med = {n: [] for n in sizes}
    for n in sizes:
        for tag, rooms in (('fix', (1, 2, 3)), ('hold', (4, 5, 6))):
            for r in rooms:
                d = json.load(open(os.path.join(RES, f's11_{tag}_n{n}_r{r}', 'result.json')))['rooms']
                med[n].append(d[str(r)]['ticks_median'])
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200); fig.patch.set_facecolor(SURF)
    X = np.arange(3)
    ax.bar(X - .2, [uni[n] for n in sizes], width=.32, color=C1, label=tx['uni'])
    for i, n in enumerate(sizes):
        ax.text(i - .2, uni[n] + 90, f'{uni[n]}', ha='center', va='bottom', fontsize=9, color=INK)
        xs = i + .2 + np.linspace(-.1, .1, 6)
        ax.plot(xs, med[n], 'o', ms=8, mfc=C2, mec=SURF, mew=1.5, label=tx['ad'] if i == 0 else None)
        ax.text(i + .2, max(med[n]) + 150, f'{int(min(med[n]))}{"〜" if lang == "ja" else "–"}{int(max(med[n]))}', ha='center', va='bottom', fontsize=9, color=INK)
    ax.set_xticks(X); ax.set_xticklabels([tx['size'](n) for n in sizes], color=INK); ax.set_xlabel(tx['x'], color=INK2)
    ax.set_ylabel(tx['y'], color=INK2); ax.set_ylim(0, 7000); ax.grid(axis='y', color='#e6e6e6', lw=.8); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'): ax.spines[sp].set_color('#bbbbbb')
    ax.tick_params(colors=INK2); ax.set_title(tx['t2'], fontsize=12, color=INK, loc='left')
    ax.legend(loc='upper left', frameon=False, fontsize=9, labelcolor=INK)
    import textwrap; fig.text(.01, .01, '\n'.join(textwrap.wrap(tx['note'], 60 if lang == 'ja' else 120)), fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(os.path.join(FIG, f'fu3_ticks_{lang}.png'), facecolor=SURF); plt.close(fig)
    return med

if __name__ == '__main__':
    out = room_figure(); print('room: ticks', out[5], 'reached', out[6], 'steps', len(out[4]) - 1)
    for lang in ('ja', 'en'):
        plt.rcParams['font.family'] = ['IPAGothic', 'DejaVu Sans'] if lang == 'ja' else ['DejaVu Sans']
        draw_room(lang, *out); print(ticks_figure(lang))
