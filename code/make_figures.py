# Draws the figures in figures/ (English and Japanese versions).
# Uses the same training data, chain and test room as fair_run.py with room seed 1 at 16x16,
# so the reachability map and the path are the ones the learned p-bit chain actually produced (not the true table).
# Usage: cd code; OMP_NUM_THREADS=1 python make_figures.py   (about 4 minutes on one CPU core)
import os, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, FancyBboxPatch
from e22_core import NA, DV
from big import BigRoom, wet_map
from chain import Chain

for f in ['/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf']:
    if os.path.exists(f): fm.fontManager.addfont(f); plt.rcParams['font.family'] = 'IPAPGothic'
plt.rcParams.update({'figure.facecolor': 'white', 'axes.edgecolor': '#52514e'})
OUT = '../figures'; os.makedirs(OUT, exist_ok=True)
INK, SUB, BLUE, ORANGE, GREEN, WALL = '#1b1b1b', '#52514e', '#2a78d6', '#eb6834', '#2f9e6e', '#3d3d3a'

seed, n = 1, 16
def run_path(idx, pr, s0, gp, rng, K=32, n_iter=3 * n + 1, max_steps=4 * n):
    """run_wet in big.py (with the check rule), also recording the path and the first wet map."""
    I, P = idx.copy(), pr.copy(); D = wet_map(big, I, P, gp, rng, K, n_iter, s0); D0 = D.copy(); s = s0; path = [s]
    for _ in range(max_steps):
        if big.sdec(s)[0] == gp: break
        q = (P[s] * D[I[s]]).sum(-1); best = np.flatnonzero(q <= q.min() + 1e-9); a = int(rng.choice(best)); s2 = Tt[s, a]
        if I[s, a][P[s, a].argmax()] != s2:
            I[s, a] = s2; P[s, a] = 0; P[s, a, 0] = 1; D = wet_map(big, I, P, gp, rng, K, n_iter, s2)
        s = s2; path.append(s)
    return path, D0


import sys, pickle
CACHE = sys.argv[1] if len(sys.argv) > 1 else None     # optional: a file to keep the trained results, for redrawing only
big = BigRoom(n, np.random.default_rng(seed * 7919 + n)); Tt = big.true_table()
if CACHE and os.path.exists(CACHE):
    order, idx, pr, s0, gp, L, path, D0 = pickle.load(open(CACHE, 'rb'))
else:
    rng = np.random.default_rng(seed); Cs, Ys = [], []
    for _ in range(4):
        small = BigRoom(8, rng); S, A, S2 = small.random_data(rng, 20000); Cs.append(small.cond(S, A)); Ys.append(small.y(S, S2))
    C = np.concatenate(Cs); Y = np.concatenate(Ys)
    ch = Chain(C.shape[1], 64, rng, 20, 0.003, 0, 0.2, log=lambda *a: None).fit(C, Y)
    SS = np.repeat(np.arange(big.NS), NA); AA = np.tile(np.arange(NA), big.NS)
    idx, pr = big.sparse_table_joint(ch.predict_joint(big.cond(SS, AA), 200, 20))
    pairs = big.pairs(Tt, np.random.default_rng(seed * 1000 + n), 100)
    s0, gp, L = max(pairs, key=lambda p: p[2])          # the longest problem in this room's test set


    path, D0 = run_path(idx, pr, s0, gp, np.random.default_rng(seed * 100000 + s0 * 7 + gp))
    order = [int(o) for o in ch.order]
    if CACHE: pickle.dump((order, idx, pr, s0, gp, L, path, D0), open(CACHE, 'wb'))


xy = lambda s: divmod(big.sdec(s)[0], n)
TXT = dict(
    en=dict(room=f'A test map ({n}×{n}, unseen in training)', ball='agent', view='model input',
            seen='3×3 obstacle neighbourhood of the agent\n+ velocity (vx, vy) + action', slide='action "right": the agent slides\nuntil it hits an obstacle',
            wet='Backward reachability sampling from the goal (learned p-bit chain)', wcb='first-reachability iteration (mean over 32 replicas)',
            start='start', goal='goal', pathl=f'path taken ({len(path) - 1} steps, shortest {L})',
            chain_t='Chain of four conditional RBMs', inp='input c\n3×3 obstacles,\nvelocity, action',
            grp=['dx', 'dy', "vx'", "vy'"], rbm='RBM', out='81 joint outcomes\n= product of\n4 conditionals',
            ch_note='Each RBM predicts one variable (3 values: −1, 0, +1) conditioned on the input and the earlier predictions.\nThe order is chosen on held-out data (this run: {}).'),
    ja=dict(room=f'評価マップ（{n}×{n}、学習では未使用）', ball='エージェント', view='モデルの入力',
            seen='エージェント周囲3×3の障害物\n＋速度（横・縦）＋行動', slide='行動「右」：障害物に当たる\nまで滑る',
            wet='ゴールからの後方到達サンプリング（学習したp-bitモデルの遷移表）', wcb='初めて到達可能になった反復回数（32レプリカ平均）',
            start='スタート', goal='ゴール', pathl=f'実際の経路（{len(path) - 1}ステップ、最短{L}ステップ）',
            chain_t='4つの条件付きRBMの連鎖', inp='入力 c\n周囲3×3の障害物\n速度・行動',
            grp=['横の変位', '縦の変位', '次の横速度', '次の縦速度'], rbm='RBM', out='81通りの同時確率\n＝4つの条件付き確率の積',
            ch_note='各RBMは、入力とそれまでの予測に条件付けて、1つの変数（−1・0・+1の3値）を予測します。\n順序は検証データで選びます（この実行：{}）。'))


def draw_room(ax, shade=None):
    img = np.where(big.obs.T, 0.0, 1.0)
    ax.imshow(img, cmap='gray', vmin=-0.3, vmax=1, origin='upper')
    if shade is not None:
        m = np.ma.masked_where(big.obs.T, shade)
        im = ax.imshow(m, cmap='Blues_r', origin='upper', alpha=0.9); return im
    ax.set_xticks([]); ax.set_yticks([])


def fig_room(lang):
    t = TXT[lang]; fig = plt.figure(figsize=(11, 5.6))
    ax = fig.add_axes([0.02, 0.05, 0.52, 0.85]); draw_room(ax); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(t['room'], fontsize=13, color=INK)
    # ball and its 3x3 view
    # a cell with several walls in view and room to slide right (to show one push)
    run = lambda c: next(k for k in range(n + 1) if big.blocked(c[0] + k + 1, c[1]))
    walls = lambda c: sum(big.blocked(c[0] + dx, c[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    bx, by = max((c for c in (divmod(f, n) for f in big.free) if 1 <= min(c) and max(c) <= n - 2 and run(c) >= 4), key=lambda c: (walls(c), run(c)))
    ax.add_patch(Rectangle((bx - 1.5, by - 1.5), 3, 3, fill=False, ec=ORANGE, lw=3))
    ax.plot(bx, by, 'o', ms=13, color=ORANGE)
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5)
    # one push to the right: slide until blocked
    x2 = bx
    while not big.blocked(x2 + 1, by): x2 += 1
    if x2 > bx + 1:
        ax.annotate('', xy=(x2, by + 0.0), xytext=(bx + 0.4, by), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=2.5))
        ax.set_xlabel(t['slide'].replace('\n', ' ' if lang == 'en' else ''), fontsize=11, color=BLUE)
    # what the network sees
    ax2 = fig.add_axes([0.62, 0.36, 0.22, 0.44])
    v = np.array([[big.blocked(bx + dx, by + dy) for dx in (-1, 0, 1)] for dy in (-1, 0, 1)])
    ax2.imshow(np.where(v, 0.0, 1.0), cmap='gray', vmin=-0.3, vmax=1)
    ax2.plot(1, 1, 'o', ms=26, color=ORANGE); ax2.set_xticks([]); ax2.set_yticks([])
    for s in ax2.spines.values(): s.set_color(ORANGE); s.set_linewidth(3)
    for k in range(4): ax2.axhline(k - 0.5, color='#bbbbb6', lw=1); ax2.axvline(k - 0.5, color='#bbbbb6', lw=1)
    ax2.set_title(t['view'], fontsize=13, color=INK)
    fig.text(0.73, 0.22, t['seen'], ha='center', va='top', fontsize=11.5, color=SUB, linespacing=1.6)
    fig.savefig(f'{OUT}/room_view_{lang}.png', dpi=150, bbox_inches='tight'); plt.close(fig)


def fig_wet(lang):
    t = TXT[lang]; fig, ax = plt.subplots(figsize=(7.4, 6.6))
    Dpos = np.array([[D0[big.sid(x * n + y, 0, 0)] for x in range(n)] for y in range(n)])
    im = draw_room(ax, Dpos); ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label(t['wcb'], fontsize=10)
    P = np.array([xy(s) for s in path], float)
    ax.plot(P[:, 0], P[:, 1], '-', color=ORANGE, lw=2.5, label=t['pathl'])
    ax.plot(*P[0], 'o', ms=12, color=ORANGE); ax.text(P[0, 0] - 0.7, P[0, 1] + 0.1, t['start'], ha='right', va='center', fontsize=10, color=INK,
                                                     bbox=dict(fc='white', ec='none', alpha=0.85))
    gx, gy = divmod(gp, n); ax.plot(gx, gy, '*', ms=20, color=GREEN, mec='white')
    ax.text(gx, gy + 1.1, t['goal'], ha='center', fontsize=10, color=INK, bbox=dict(fc='white', ec='none', alpha=0.85))
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=10)
    ax.set_title(t['wet'], fontsize=12.5, color=INK)
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5)
    fig.savefig(f'{OUT}/wet_path_{lang}.png', dpi=150, bbox_inches='tight'); plt.close(fig)


def fig_chain(lang):
    t = TXT[lang]; fig, ax = plt.subplots(figsize=(12.6, 4.4)); ax.set_xlim(0, 12.6); ax.set_ylim(0, 4.4); ax.axis('off')
    def box(x, y, w, h, txt, ec, fc='white', fs=10.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=fc, ec=ec, lw=1.8))
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, color=INK, linespacing=1.4)
    def arr(x0, y0, x1, y1, c=SUB):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=c, lw=1.6))
    ax.text(0.1, 4.1, t['chain_t'], fontsize=13.5, color=INK)
    box(0.1, 1.9, 2.3, 1.2, t['inp'], SUB, fs=9.5)
    names = [t['grp'][g] for g in order]
    for k in range(4):
        x = 2.9 + k * 1.95
        box(x, 2.0, 1.55, 1.0, f"{t['rbm']} {k + 1}\n→ {names[k]}", ORANGE, '#fdeee6')
        arr(2.42, 2.5, x - 0.02, 2.5) if k == 0 else arr(x - 0.4, 2.5, x - 0.02, 2.5)
        if k < 3:
            ax.annotate('', xy=(x + 1.95 + 0.4, 3.05), xytext=(x + 0.78, 3.05),
                        arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=1.2, ls='--', connectionstyle='arc3,rad=-0.35'))
    box(2.9 + 4 * 1.95 - 0.15, 1.9, 2.0, 1.2, t['out'], GREEN, '#e3f4ec', fs=9.5)
    arr(2.9 + 3 * 1.95 + 1.57, 2.5, 2.9 + 4 * 1.95 - 0.17, 2.5, GREEN)
    ax.text(0.1, 1.2, t['ch_note'].format(' → '.join(names)), fontsize=10, color=SUB, va='top', linespacing=1.6)
    fig.savefig(f'{OUT}/chain_{lang}.png', dpi=150, bbox_inches='tight'); plt.close(fig)


print('order', order, 'problem', s0, gp, 'shortest', L, 'steps', len(path) - 1)
for lang in ['en', 'ja']: fig_room(lang); fig_wet(lang); fig_chain(lang)
