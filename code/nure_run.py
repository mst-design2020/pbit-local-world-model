# 本番：部屋ごとに 学ぶ→予想を測る→作戦を立てて流す。結果は部屋ごとにJSONで保存（途中から再開できる）。
import os, json, time
import numpy as np
from e22_core import *
from nure_plan import make_wet_planner

# ---- 先に決めた設定（開発用の部屋0で決めた。本番は部屋1〜5、決めたら変えない） ----
CFG = dict(
    n_data=20000, n_test_trans=2000, obstacle_rate=0.15,
    rbm_H=512, rbm_lr=0.3, rbm_k=5, rbm_epochs=300,
    mlp_hidden=128, mlp_epochs=30,
    table_sweeps=200, table_burn=20, T=10,
    flow_iter=20, flow_fade=0.9,
    wet_K=32, wet_iter=25, wet_dt=0.25,
    max_steps=30, n_pairs=100,
)
METHODS = ['random', 'cem_true', 'wet_true', 'cem_mlp', 'flow_mlp', 'wet_mlp', 'cem_rbm', 'flow_rbm', 'wet_rbm', 'weta_rbm']

def run_room(seed, out_dir, cfg=CFG, methods=METHODS, log=print):
    path = os.path.join(out_dir, f'room{seed}.json')
    res = json.load(open(path)) if os.path.exists(path) else {'seed': seed, 'cfg': cfg, 'methods': {}}
    rng = np.random.default_rng(seed)
    room = Room(rng, cfg['obstacle_rate']); Tt = true_table(room)
    S, A, S2 = random_data(room, rng, cfg['n_data'])
    St, At, S2t = random_data(room, rng, cfg['n_test_trans'])
    t = time.time()
    rbm = RBM(cfg['rbm_H'], rng)
    rbm.train_multi(S, A, S2, cfg['rbm_epochs'], lr=cfg['rbm_lr'], k=cfg['rbm_k'])
    res['rbm_train_sec'] = time.time() - t
    mlp = MLP(cfg['mlp_hidden'], rng); mlp.train(S, A, S2, cfg['mlp_epochs'])
    tabs = {'rbm': rbm.cond_table(cfg['table_sweeps'], cfg['table_burn']), 'mlp': mlp.cond_table()}
    tb = np.zeros((NS, NA, NS)); tb[np.arange(NS)[:, None], np.arange(NA)[None], Tt] = 1; tabs['true'] = tb
    res['fwd_acc'] = {k: float((tabs[k][St, At].argmax(-1) == S2t).mean()) for k in ('rbm', 'mlp')}
    log(f"部屋{seed}: 予想の当たり p-bitのネットワーク {res['fwd_acc']['rbm']:.3f} / NN {res['fwd_acc']['mlp']:.3f}")
    pairs = make_pairs(room, Tt, np.random.default_rng(seed * 1000 + 7), cfg['n_pairs'])
    for m in methods:
        if m in res['methods']:
            continue
        rows = []; t = time.time()
        for (s0, gp, L) in pairs:
            r = np.random.default_rng(seed * 100000 + s0 * 100 + gp)
            t1 = time.time()
            kind = m.split('_')[0]; src = m.split('_')[-1]
            if kind == 'random':
                pl = lambda s: (int(r.integers(NA)), 0, 1.0)
            elif kind == 'cem':
                pl = lambda s, tb=tabs[src]: plan_cem(tb, s, gp, cfg['T'], r)
            elif kind == 'flow':
                pl, _ = make_flow_planner(tabs[src], gp, cfg['flow_iter'], cfg['flow_fade'], r)
            elif kind == 'wet':
                pl, _ = make_wet_planner(tabs[src], gp, r, cfg['wet_K'], cfg['wet_iter'])
            elif kind == 'weta':
                pl, _ = make_wet_planner(tabs[src], gp, r, cfg['wet_K'], cfg['wet_iter'], cfg['wet_dt'])
            ok, steps, cost, doubts = run_episode(room, Tt, s0, gp, pl, cfg['max_steps'])
            rows.append(dict(ok=bool(ok), steps=int(steps), L=int(L), cost=int(cost), sec=time.time() - t1,
                             doubt=float(np.mean(doubts)) if doubts else 0.0))
        res['methods'][m] = rows
        log(f"  {m:10s} 成功 {np.mean([x['ok'] for x in rows]):.2f}  時間 {time.time() - t:.0f}秒")
        json.dump(res, open(path, 'w'), ensure_ascii=False)
    return res
