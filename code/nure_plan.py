# 濡れのp-bit：状態ごとに0/1のp-bitを置き、ゴールの状態を押さえて濡らす。
# 各p-bitは「濡れた所へ1歩で行ける確からしさ」（ネットワークの予想の表から）で濡れる。一度濡れたら濡れたまま。
# 初めて濡れた時刻＝ゴールまでの歩数の見積もり。写しK個の平均。毎手、次の状態の見積もりが一番小さくなる手を選ぶ。
import numpy as np
from e22_core import *

def wet_map(table, goal_pos, rng, K=32, n_iter=25, dt=None):
    goal = np.array([sdec(s)[0] == goal_pos for s in range(NS)])
    w = np.repeat(goal[None], K, 0).astype(float)
    first = np.where(goal, 0, n_iter + 1)[None].repeat(K, 0).astype(float)
    n = n_iter if dt is None else int(n_iter / dt)
    for k in range(1, n + 1):
        p = np.einsum('saj,kj->ksa', table, w).max(-1)
        new = (rng.random(p.shape) < p) & (w == 0)
        if dt is not None:                       # 非同期：各p-bitがばらばらの時刻に目を覚ます
            new &= rng.random(p.shape) < dt
        first[new] = k if dt is None else k * dt; w[new] = 1
    return first.mean(0), n * NS * NA * K       # 数え方：見た『状態と手の組』の数×写し

def make_wet_planner(table, goal_pos, rng, K=32, n_iter=25, dt=None):
    D, build = wet_map(table, goal_pos, rng, K, n_iter, dt)
    b = [build]
    def planner(s):
        q = table[s] @ D
        best = np.flatnonzero(q <= q.min() + 1e-9)
        cost = NA + b[0]; b[0] = 0
        return int(rng.choice(best)), cost, float(1 - 1 / len(best))
    return planner, D
