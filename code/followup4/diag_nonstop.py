# Why does our stopping rule not stop? Re-run chain 0 of chosen problems (same seeds as s12 main) and trace:
# - the last tick with a meaningful action change, and the states that caused changes after the network reached VI level
# - whether forward/backward consistency held, the exact Q gap (vi_disc on the learned table) at the flipping states
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '../followup3'))
import s12, s9, s11
from s9 import WindRoom, build_tables, goal_set, bfs, NA
from s10 import vi_disc

def problems(room, cfg, n_q):
    rng = np.random.default_rng(room + 7); nq = 0; tries = 0
    while nq < n_q and tries < 50 * n_q:
        tries += 1
        s0 = rng.integers(room_obj.NS); gp = room_obj.cells[rng.integers(room_obj.NS)]; g = goal_set(room_obj, gp)
        if g[s0]: continue
        L = bfs(room_obj, s0, g)
        if L is None or L < cfg['min_L']: continue
        nq += 1; yield nq, s0, g, L

todo = json.load(open(sys.argv[1])); out = []
by = {}
for n, r, q in todo: by.setdefault((n, r), []).append(q)
for (n, r), qs in sorted(by.items()):
    cfg = dict(s12.CFG); cfg.update(s11.SIZE[n]); cfg['gamma'] = 1 - 1 / (2 * cfg['n']); cfg['K'] = int(cfg['n'] * cfg['Kper'])
    net = s9.train_nn(cfg, np.random.default_rng(0)); room_obj = WindRoom(r, cfg); T = build_tables(room_obj, net, cfg); nidx, npr, _ = T['nn']
    for q, s0, g, L in problems(r, cfg, max(qs)):
        if q not in qs: continue
        v, Qv, _ = vi_disc(nidx, npr, g, cfg['gamma']); qs_ = np.sort(Qv, -1); gap = (qs_[:, -1] - qs_[:, -2]) / np.maximum(qs_[:, -1], 1e-9)
        N = s12.Net(nidx, npr, g, cfg, np.random.default_rng([n, r, q, 0]), s0)
        cons_ticks = 0; changes = []; last_prev = 0; T_ = cfg['max_ticks']
        for t in range(1, T_ + 1):
            dprev = N.dec_prev.copy() if N.dec_prev is not None else None
            N.step()
            if N.last == t and dprev is not None:
                ch = np.where((N.dec_prev != dprev) & ~g)[0]
                changes.append((t, ch.tolist()))
            cons_ticks += N.consistent()
        late = [c for c in changes if c[0] > T_ // 4]
        st = [s for _, ch in late for s in ch]
        cnt = np.bincount(st, minlength=len(g)) if st else np.zeros(len(g), int)
        top = np.argsort(-cnt)[:5]
        rec = dict(n=n, room=r, q=q, n_changes=len(changes), n_late=len(late), last=changes[-1][0] if changes else 0,
                   cons_frac=cons_ticks / T_, late_states=int((cnt > 0).sum()),
                   top=[dict(s=int(s), times=int(cnt[s]), rel_gap=float(gap[s]), occ=float(N.occ[s] / N.occ.max())) for s in top if cnt[s] > 0],
                   median_gap_all=float(np.median(gap[~g])), m_s0=float(N.m[s0]))
        out.append(rec); print(json.dumps(rec), flush=True)
json.dump(out, open(sys.argv[2], 'w'), indent=1)
