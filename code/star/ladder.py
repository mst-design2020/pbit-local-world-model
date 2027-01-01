# ★段0-1：梯子（物1個の迷路）。計画 plans/star/PLAN_star_s0_detail_v0_4_ja.md §2。
# 使い方：python3 ladder.py <マップの種> <学習のシード> <世界 det|slip> <段> <出力フォルダ> [repro=1]
# 段：L0 L0s L1 L1_128 L1_512 L1c L1c1 L1a L2 L2_128 L2_512 L3 L1f L1fc L2f L2fc
# データは anydir.py と同じ乱数の並びで作る（同じ種なら s4 と同じデータ・同じ正解・同じ試験用の部屋）。
# 学習・クランプの選び方は学習のシードから、読み出しのサンプリングは別の系列から。repro=1 の時だけ、
# L3 を anydir.py と同じ乱数の続きで学ぶ（保存された重みとの一致を確かめるため）。
import os, sys, json, time, pickle, itertools, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', 'followup'))
from e22_core import softmax, sig, NA
from big import BigRoom
import anydir
from anydir import GROUPS, OFF, NG, NVIS, QUERIES, make_room, make_xy, truth_counts, evaluate, random_free, codes
from exact_bm import ExactBM, lateral_mask, all_pairs
from chain import Chain, SmallRBM

RANGES = json.load(open(os.path.join(HERE, '..', '..', 'results', 'star', 's0_ranges.json')))
BASE = dict(anydir.CFG)
BASE.update(lateral=1, start='mf')          # s4 本番の設定（results/followup/step1/seed1.json の cfg）
OUTS = [3, 4, 5, 6]; INS = [0, 1, 2]
MASK_L1 = lateral_mask([(i, o) for i in INS for o in OUTS])            # 速さ・行動 ↔ 出力（クランプ時は直接のバイアス）
MASK_L1a = lateral_mask([(i, o) for i in INS for o in OUTS] + all_pairs(OUTS))
MASK_L2 = lateral_mask(all_pairs(range(NG)))                             # s4 と同じ（同じ組の中だけ 0）


def plain_params(H, mask):
    return 9 * H + NVIS * H + 9 * NVIS + NVIS + H + int(mask.sum() // 2)


def matched_H(H, F, mask):
    """掛け算項（F 因子）を足した時と同じパラメータ数になる、掛け算項なしの隠れの数"""
    target = plain_params(H, mask) + F * (9 + NVIS + H); per = 9 + NVIS + 1
    return int(round((target - plain_params(0, mask)) / per))


SPEC = {   # 段 → (形, 隠れ, 掛け算の因子, つなぎ方, 学び方, free の決め方)
    'L1': ('bm', 256, 0, MASK_L1, 'exact', 'fwd'), 'L1_128': ('bm', 128, 0, MASK_L1, 'exact', 'fwd'),
    'L1_512': ('bm', 512, 0, MASK_L1, 'exact', 'fwd'),
    'L1c': ('bm', 256, 0, MASK_L1, 'cd', 'fwd'), 'L1c1': ('bm', 128, 0, MASK_L1, 'cd', 'fwd'),
    'L1a': ('bm', 256, 0, MASK_L1a, 'exact', 'fwd'),
    'L2': ('bm', 256, 0, MASK_L2, 'exact', 'rand'), 'L2_128': ('bm', 128, 0, MASK_L2, 'exact', 'rand'),
    'L2_512': ('bm', 512, 0, MASK_L2, 'exact', 'rand'),
    'L3': ('bm', 128, 0, MASK_L2, 'cd', 'rand'),
    'L1f': ('bm', 256, 256, MASK_L1, 'exact', 'fwd'), 'L1fc': ('bm', matched_H(256, 256, MASK_L1), 0, MASK_L1, 'exact', 'fwd'),
    'L2f': ('bm', 256, 256, MASK_L2, 'exact', 'rand'), 'L2fc': ('bm', matched_H(256, 256, MASK_L2), 0, MASK_L2, 'exact', 'rand'),
}


def world_cfg(world):
    c = dict(BASE); c['slip'] = 0.25 if world == 'slip' else 0.0
    if os.environ.get('STAR_SMOKE'):      # 動作確認だけ（本番では使わない）
        c.update(steps_per_room=2000, truth_rooms=5, truth_steps=4000, epochs=1, test_steps=300, min_count=2)
    return c


def build_data(seed, cfg, cache_dir):
    """anydir.main と同じ順：rng(seed) で学習用の部屋、rng(seed+1e6) で正解の数え上げと試験用の部屋。正解はキャッシュ。"""
    rng = np.random.default_rng(seed); W, V, rooms = [], [], []
    for _ in range(cfg['n_rooms']):
        r = make_room(cfg, rng); w, v = make_xy(r, rng, cfg['steps_per_room']); W.append(w); V.append(v)
    W = np.concatenate(W); V = np.concatenate(V)
    os.makedirs(cache_dir, exist_ok=True)
    cp = f"{cache_dir}/truth_seed{seed}_slip{cfg['slip']}_r{cfg['truth_rooms']}x{cfg['truth_steps']}.pkl"
    tr = np.random.default_rng(seed + 10 ** 6)
    if os.path.exists(cp):
        truth, st = pickle.load(open(cp, 'rb')); tr.bit_generator.state = st
    else:
        truth = truth_counts(cfg, tr); tmp = f'{cp}.{os.getpid()}.tmp'
        pickle.dump((truth, tr.bit_generator.state), open(tmp, 'wb')); os.replace(tmp, cp)
    rooms = [make_room(cfg, tr) for _ in range(cfg['test_rooms'])]          # anydir.main と同じ順（部屋を全部作ってから）
    test = [make_xy(r, tr, cfg['test_steps']) for r in rooms]
    return rng, W, V, truth, test


# ---- 最初の迷路の連鎖（L0）。K=0 の条件つき RBM は厳密に p(y|c) を出せる ----
def small_exact(net, X):
    hc = X @ net.Wc + net.bh; act = hc[:, None] + (np.eye(3) @ net.Wy)[None]
    return softmax(X @ net.B + net.by + np.logaddexp(0, act).sum(-1))


class ExactChain(Chain):
    """Chain と同じ学び方。順番を選ぶ時の確かめ（取っておいた2割）を厳密な読み出しで行う（元は predict(60,10)）。"""
    def fit(s, C, Y):
        n = len(C); perm = s.rng.permutation(n); nv = int(n * s.val_frac); va, tr = perm[:nv], perm[nv:]
        G = [Y[:, 3 * g:3 * g + 3] for g in range(4)]; order, nets, left = [], [], [0, 1, 2, 3]
        while left:
            best = None
            for g in left:
                Xc = np.concatenate([C] + [G[o] for o in order], 1)
                net = SmallRBM(Xc.shape[1], s.H, s.rng, s.K); net.fit(Xc[tr], G[g][tr], s.epochs, s.lr)
                a = float((small_exact(net, Xc[va]).argmax(1) == G[g][va].argmax(1)).mean())
                if best is None or a > best[0]: best = (a, g, net)
            order.append(best[1]); nets.append(best[2]); left.remove(best[1])
        s.order, s.nets = order, nets
        return s


def chain_joint_exact(ch, Ca):
    m = len(Ca); J = np.zeros((m,) + (3,) * 4); cache = {}
    for vals in itertools.product(range(3), repeat=4):
        p = np.ones(m)
        for k, g in enumerate(ch.order):
            key = (k, vals[:k])
            if key not in cache:
                cache[key] = small_exact(ch.nets[k], np.concatenate([Ca] + [np.eye(3)[[vals[j]] * m] for j in range(k)], 1))
            p = p * cache[key][:, vals[k]]
        idx = [0] * 4
        for k, g in enumerate(ch.order): idx[g] = vals[k]
        J[(slice(None),) + tuple(idx)] = p
    return J.reshape(m, 81)        # 並び：ずれx ずれy 速さx 速さy（anydir の fwd と同じ行優先）


# ---- 学習 ----
def train_bm(spec, W, V, cfg, rng, log):
    form, H, F, mask, how, fr = spec
    net = ExactBM(H, rng, mask, F=F, init=cfg['init'], start=cfg['start'])
    for e in range(cfg['epochs']):
        perm = rng.permutation(len(W))
        for i in range(0, len(W), 100):
            b = perm[i:i + 100]; free = OUTS if fr == 'fwd' else random_free(rng)
            g = net.grad_exact(W[b], V[b], free) if how == 'exact' else net.grad(W[b], V[b], free, cfg['K'])
            net.step(g, cfg['lr'])
        log(f'  {e + 1}/{cfg["epochs"]}')
    return net


def first_maze_acc(seed, predict_fwd):
    """最初の迷路の定義：BigRoom(8)（種 seed*7919+8）のすべての（状態, 行動）で、81通りの一番が正しい割合"""
    big = BigRoom(8, np.random.default_rng(seed * 7919 + 8)); Tt = big.true_table()
    SS = np.repeat(np.arange(big.NS), NA); AA = np.tile(np.arange(NA), big.NS); Ca = big.cond(SS, AA); Ya = big.y(SS, Tt[SS, AA])
    live = np.array([big.sdec(s)[0] in big.free for s in SS])
    truth = Ya[:, 0:3].argmax(1) * 27 + Ya[:, 3:6].argmax(1) * 9 + Ya[:, 6:9].argmax(1) * 3 + Ya[:, 9:12].argmax(1)
    J = predict_fwd(Ca[:, :9], np.concatenate([Ca[:, 9:], Ya], 1), Ca)
    return float((J.argmax(1) == truth)[live].mean())


def eval_all(pred, truth, test, W, V, queries, cfg):
    """s4 の定義（試験用の部屋ごとと全体）、学習用の部屋（先頭1万件）。pred(W, V, free) → 同時の割合"""
    out = {}
    for q in queries:
        free = QUERIES[q]; clamp = [g for g in range(NG) if g not in free]; r = {'rooms': []}
        Wt = np.concatenate([t[0] for t in test]); Vt = np.concatenate([t[1] for t in test])
        Pt = pred(Wt, Vt, free); r['all'] = evaluate(Pt, truth[q], Wt, Vt, free, clamp, cfg['min_count']); o = 0
        for w, v in test:
            r['rooms'].append(evaluate(Pt[o:o + len(w)], truth[q], w, v, free, clamp, cfg['min_count'])); o += len(w)
        Wtr, Vtr = W[:10000], V[:10000]
        r['train'] = evaluate(pred(Wtr, Vtr, free), truth[q], Wtr, Vtr, free, clamp, cfg['min_count'])
        out[q] = r
    return out


def batched(fn, bs=500):
    def f(W, V, free):
        return np.concatenate([fn(W[i:i + bs], V[i:i + bs], free) for i in range(0, len(W), bs)])
    return f


def main(seed, tseed, world, rung, out, repro=False):
    log = lambda *a: print(*a, flush=True); cfg = world_cfg(world); t0 = time.time()
    drng, W, V, truth, test = build_data(seed, cfg, os.path.join(out, '..', 'truth_cache'))
    trng = drng if repro else np.random.default_rng([seed, tseed, 11])
    rrng = np.random.default_rng([seed, tseed, 23])
    res = dict(seed=seed, train_seed=tseed, world=world, rung=rung, repro=repro, cfg=cfg)
    if rung in ('L0', 'L0s'):
        C = np.concatenate([W, V[:, :11]], 1); Y = V[:, 11:]
        cls = ExactChain if rung == 'L0' else Chain
        ch = cls(C.shape[1], 64, trng, cfg['epochs'], cfg['lr'], 0, 0.2, log=lambda *a: None).fit(C, Y)
        pf = lambda Wq, Vq, free: chain_joint_exact(ch, np.concatenate([Wq, Vq[:, :11]], 1))
        res['order'] = [int(o) for o in ch.order]
        res['params'] = int(sum(n.Wc.size + n.Wy.size + n.B.size + n.by.size + n.bh.size for n in ch.nets))
        res['q'] = eval_all(batched(pf), truth, test, W, V, ['fwd'], cfg)
        if world == 'det': res['first_maze_acc'] = first_maze_acc(seed, lambda a, b, Ca: chain_joint_exact(ch, Ca))
    else:
        spec = SPEC[rung]
        if rung == 'L1c1':      # 開発の経過の失敗の再現（1マップ×2万、隠れ128）。確かめ専用、崩れの判定に混ぜない
            W_, V_ = W[:cfg['steps_per_room']], V[:cfg['steps_per_room']]
        else:
            W_, V_ = W, V
        if rung == 'L3' and repro:
            net0 = anydir.train_rbm(W_, V_, cfg, trng, lambda *a: None)
            net = ExactBM(128, trng, MASK_L2); net.P = net0.P; net.rng = rrng
        else:
            net = train_bm(spec, W_, V_, cfg, trng, lambda *a: None); net.rng = rrng
        res['params'] = net.nparams(); res['H'] = net.H; res['F'] = net.F
        queries = ['fwd'] if spec[5] == 'fwd' else ['fwd', 'back', 'act']
        res['q'] = eval_all(batched(net.cond_exact), truth, test, W, V, queries, cfg)
        if world == 'det':
            res['first_maze_acc'] = first_maze_acc(seed, lambda a, b, Ca: net.cond_exact(a, b, OUTS))
        if rung == 'L3':        # s4 と同じサンプリングの読み出しも
            samp = lambda Wq, Vq, free: net.run(Wq, Vq, free, cfg['sweeps'], cfg['burn'], want_joint=free)[1]
            res['q_sampling'] = eval_all(samp, truth, test, W, V, queries, cfg)
            if world == 'det':
                res['first_maze_acc_sampling'] = first_maze_acc(seed, lambda a, b, Ca: net.run(a, b, OUTS, cfg['sweeps'], cfg['burn'], want_joint=OUTS)[1])
        if repro and rung == 'L3':
            os.makedirs(out, exist_ok=True); np.savez(f'{out}/L3_params_seed{seed}_{world}.npz', **net.P)
    res['sec'] = time.time() - t0
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f'{out}/{rung}_{world}_m{seed}_t{tseed}{"_repro" if repro else ""}.json', 'w'), ensure_ascii=False, indent=1)
    log(rung, world, seed, tseed, {q: (round(v['all']['top'], 4), round(v['all']['tv'], 4)) for q, v in res['q'].items()},
        res.get('first_maze_acc'), f"{res['sec']:.0f}s")
    return res


if __name__ == '__main__':
    a = sys.argv
    main(int(a[1]), int(a[2]), a[3], a[4], a[5], len(a) > 6 and a[6] == 'repro=1')
