# s16 (2026-12-09/10): planning while moving. The follow-up 3/4 network keeps running between steps of the agent.
# Each step: observe, update the model tables, let the network run until its stopping rule fires or a per-step deadline D,
# then take one step in the true world. The world changes partway (three kinds of change). See plans/PLAN_S16.md.
# Settings (2x2x2): A warm start (keep the network state between steps), B check only states the forward rollouts from the
# current position visit, C urgency (threshold relaxes as the per-step deadline approaches).
# Baselines: fixed ticks per step (with and without warm start), value iteration on the agent's own model each step
# ("planner oracle"), value iteration on the true world ("upper reference").
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../followup3')); sys.path.insert(0, os.path.join(HERE, '../followup4'))
import s9, s11
from s9 import WindRoom, goal_set, bfs, NA, ACT, softmax
from s10 import vi_disc
from s12 import Net


# ---------------- world and tables ----------------
class Tables:
    """Transition tables over the fixed state list of a room, rebuilt from (rocks, per-cell drift distributions)."""
    def __init__(self, room, width):
        self.room = room; self.NS = room.NS; self.width = width
        self.cx = np.array([p[0] for p in room.cells]); self.cy = np.array([p[1] for p in room.cells])
        self.sid = -np.ones((room.n, room.n), int)
        for k, p in enumerate(room.cells): self.sid[p] = k

    def build(self, obs, Pcell):
        """obs: (n,n) bool rocks. Pcell: (NS, NO) drift distribution at each state's cell (used as the 'after-action' cell).
        Returns idx (NS,NA,W) int32, pr (NS,NA,W): destinations merged, sorted by probability, padded with (self, 0)."""
        r = self.room; n = r.n; NS = self.NS; W = self.width
        def free(x, y): return (x >= 0) & (x < n) & (y >= 0) & (y < n) & ~obs[np.clip(x, 0, n - 1), np.clip(y, 0, n - 1)]
        ax = self.cx[:, None] + ACT[None, :, 0]; ay = self.cy[:, None] + ACT[None, :, 1]           # (NS,NA) intended cell
        ok = free(ax, ay); ax = np.where(ok, ax, self.cx[:, None]); ay = np.where(ok, ay, self.cy[:, None])
        tx = ax[..., None] + r.DX; ty = ay[..., None] + r.DY                                     # (NS,NA,NO)
        ok2 = free(tx, ty); tx = np.where(ok2, tx, ax[..., None]); ty = np.where(ok2, ty, ay[..., None])
        dest = self.sid[tx, ty]                                                                  # (NS,NA,NO)
        mid = self.sid[ax, ay]                                                                   # state of the after-action cell
        p = Pcell[mid]                                                                           # (NS,NA,NO)
        rows = np.repeat(np.arange(NS * NA), dest.shape[-1]); key = rows * NS + dest.ravel(); w = p.ravel()
        keep = w > 0; key, w, rows = key[keep], w[keep], rows[keep]
        uk, inv = np.unique(key, return_inverse=True); ws = np.bincount(inv, weights=w)
        ur = uk // NS; ud = uk % NS
        order = np.lexsort((-ws, ur)); ur, ud, ws = ur[order], ud[order], ws[order]
        start = np.searchsorted(ur, np.arange(NS * NA)); rank = np.arange(len(ur)) - start[ur]
        if rank.max() >= W: raise ValueError(f'table width {W} too small ({rank.max() + 1})')
        idx = np.repeat(np.arange(NS), NA)[:, None].repeat(W, 1).astype(np.int32); pr = np.zeros((NS * NA, W))
        idx[ur, rank] = ud; pr[ur, rank] = ws
        return idx.reshape(NS, NA, W), pr.reshape(NS, NA, W)


class World:
    """True world: rocks and wind level per cell. Changes are part of the problem definition (PLAN_S16)."""
    def __init__(self, room, cfg):
        self.room = room; self.cfg = cfg; self.obs = room.obs.copy(); self.lev = room.lev.copy(); self.L = len(cfg['levels'])
        self.P_true = np.stack([room.drift_prob(sg) for sg in cfg['levels']])

    def Pcell(self, cells_xy):
        return self.P_true[self.lev[cells_xy]]

    def land(self, p, a, rng):
        r = self.room; x, y = p[0] + ACT[a][0], p[1] + ACT[a][1]
        if not self._free(x, y): x, y = p
        j = rng.choice(r.NO, p=self.P_true[self.lev[x, y]])
        tx, ty = x + r.DX[j], y + r.DY[j]
        return ((tx, ty) if self._free(tx, ty) else (x, y)), (x, y)

    def _free(self, x, y):
        n = self.room.n; return 0 <= x < n and 0 <= y < n and not self.obs[x, y]


def bfs_path(world, s, g_cells):
    """Shortest 4-neighbour path (wind ignored) on the current true rocks; returns list of cells or None."""
    from collections import deque
    n = world.room.n; prev = {s: None}; q = deque([s])
    while q:
        p = q.popleft()
        if p in g_cells:
            out = [p]
            while prev[out[-1]] is not None: out.append(prev[out[-1]])
            return out[::-1]
        for d in ACT[1:]:
            t = (p[0] + d[0], p[1] + d[1])
            if world._free(*t) and t not in prev: prev[t] = p; q.append(t)
    return None


def apply_change(kind, world, pos, g_cells, rng):
    """One-off change at the change step. Returns a description. 'drift' only arms the gradual change."""
    path = bfs_path(world, pos, g_cells)
    if path is None or len(path) < 3: return dict(kind=kind, applied=False)
    mid = path[len(path) // 2]
    if kind == 'block':   # a 3x3 block of rock centred on the middle of the remaining shortest path, kept only if a path remains
        cand = [(mid[0] + i, mid[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        for size in (cand, [mid]):
            cells = [c for c in size if world._free(*c) and c != pos and c not in g_cells]
            old = world.obs.copy()
            for c in cells: world.obs[c] = True
            if bfs_path(world, pos, g_cells) is not None: return dict(kind=kind, applied=True, cells=[list(map(int, c)) for c in cells])
            world.obs[:] = old
        return dict(kind=kind, applied=False)
    if kind == 'gust':    # band of width 3 across the room, perpendicular to the path direction at the middle, set to the strongest level
        i = len(path) // 2; a, b = path[max(i - 1, 0)], path[min(i + 1, len(path) - 1)]
        horiz = abs(b[1] - a[1]) >= abs(b[0] - a[0])   # path moves along y -> band spans x (rows fixed in y)
        if horiz: world.lev[:, max(mid[1] - 1, 0):mid[1] + 2] = world.L - 1
        else: world.lev[max(mid[0] - 1, 0):mid[0] + 2, :] = world.L - 1
        return dict(kind=kind, applied=True, mid=list(map(int, mid)), horiz=bool(horiz))
    if kind == 'drift': return dict(kind=kind, applied=True)
    raise ValueError(kind)


def drift_step(world, rng):
    """Gradual change: each step, NS/(2n) random free cells move their wind level by one (up or down, clipped)."""
    r = world.room; k = max(1, int(round(r.NS / (2 * r.n))))
    for j in rng.choice(r.NS, k, replace=False):
        c = r.cells[j]; world.lev[c] = int(np.clip(world.lev[c] + rng.choice([-1, 1]), 0, world.L - 1))


# ---------------- the agent's model ----------------
class Belief:
    """Agent's model: known rocks (seen in a (2v+1)^2 window) and, per cell, probabilities over wind levels.
    Wind is not seen; it is inferred from where the agent was carried (discounted Bayes filter with a change probability).
    The change rate h is itself estimated from the evidence (running mean of the posterior change probability), not set by hand."""
    def __init__(self, room, cfg, P_model):
        self.room = room; self.obs = room.obs.copy(); L = len(cfg['levels']); self.L = L
        self.b = np.zeros((room.n, room.n, L)); self.b[np.arange(room.n)[:, None], np.arange(room.n)[None, :], room.lev] = 1.0
        self.P = P_model; self.view = cfg['view']; self.h_sum = 0.0; self.h_n = 0; self.surprise = []

    @property
    def h(self): return (self.h_sum + 1.0) / (self.h_n + 2.0)   # running mean of the change probability (Laplace start)

    def see(self, world, pos):
        v = self.view; n = self.room.n; x0, x1 = max(pos[0] - v, 0), min(pos[0] + v + 1, n); y0, y1 = max(pos[1] - v, 0), min(pos[1] + v + 1, n)
        ch = (self.obs[x0:x1, y0:y1] != world.obs[x0:x1, y0:y1]).any(); self.obs[x0:x1, y0:y1] = world.obs[x0:x1, y0:y1]; return bool(ch)

    def feel(self, mid, landed):
        """mid: after-action cell, landed: where the agent ended up. Update the wind belief at mid."""
        r = self.room
        tx, ty = mid[0] + r.DX, mid[1] + r.DY
        ok = (tx >= 0) & (tx < r.n) & (ty >= 0) & (ty < r.n)
        ok[ok] &= ~self.obs[tx[ok], ty[ok]]
        tx = np.where(ok, tx, mid[0]); ty = np.where(ok, ty, mid[1])
        hitj = (tx == landed[0]) & (ty == landed[1])
        lik = self.P[:, hitj].sum(-1) + 1e-12                         # P(landed | level) for each level
        b = self.b[mid]; u = np.full(self.L, 1.0 / self.L); h = self.h
        Lb = float(b @ lik); Lu = float(u @ lik)
        c = h * Lu / (h * Lu + (1 - h) * Lb)                          # posterior probability that the cell changed
        post = (1 - c) * (b * lik / Lb) + c * (u * lik / Lu)
        old = b.copy(); self.b[mid] = post; self.h_sum += c; self.h_n += 1
        # surprise relative to the expected surprise under the belief (the 'slip' gauge)
        pl = self.P.T @ b; ent = -(pl[pl > 0] * np.log(pl[pl > 0])).sum()
        self.surprise.append(float(-np.log(max(Lb, 1e-12)) / max(ent, 1e-9)))
        return float(np.abs(post - old).sum())

    def Pcell(self):
        r = self.room; return np.einsum('kl,lo->ko', self.b[tuple(np.array(r.cells).T)], self.P)


# ---------------- the network with a replaceable table ----------------
class MoveNet(Net):
    def set_table(self, idx, pr):
        self.idx, self.pr = idx, pr; self.pr32 = pr.astype(np.float32)
        self.cdf = np.cumsum(pr, -1); self.cdf[..., -1] = 1.0

    def set_start(self, s):
        self.s0 = s; self.walk[:] = s; self.trips = 0; self.succ = 0


def think(net, st, cfg, D, A, B, C, changed_states):
    """Run the network for one agent step. st: per-network bookkeeping (history, wave arrival times). Returns ticks used and gauges."""
    tau0 = cfg['tau0']; gamma = cfg['gamma']; g = net.g; ng = ~g; NS = net.NS
    thr = cfg['eps'] * (1 - gamma) / (2 * gamma)
    if len(changed_states):
        net.n[changed_states] = float(tau0)
        st['origin'][changed_states] = st['T'] + 1; st['arrive'][changed_states] = st['T'] + 1
    lamps = float(np.isin(np.arange(NS), changed_states)[ng].mean()) if len(changed_states) else 0.0
    flips = 0; used = 0
    while True:
        prev_dec = net.dec_prev.copy() if net.dec_prev is not None else None
        net.step(); used += 1; st['T'] += 1; T = st['T']
        st['hist'].append(net.m.copy())
        if len(st['hist']) > tau0 + 1: st['hist'].pop(0)
        if prev_dec is not None: flips += int(((net.dec_prev != prev_dec) & ng).sum())
        # unsettled: own change over the last tau0 ticks above the threshold (relative to own value), or not enough history
        if len(st['hist']) >= tau0 + 1:
            chg = np.abs(st['hist'][-1] - st['hist'][0])
            th = thr * net.m * (D / max(D - used, 1e-9) if C else 1.0)
            U = (chg > th) & ng
        else:
            U = ng.copy()
        st['origin'][U] = T; st['arrive'][U] = T
        # the 'still changing' wave travels upstream one hop per tick along the read-out action (like the values themselves)
        dec = net.cnt.argmax(-1); succ_origin = st['origin'][net.idx[np.arange(NS), dec]].max(-1)
        newer = succ_origin > st['origin']; st['origin'][newer] = succ_origin[newer]; st['arrive'][newer] = T
        settled = (T - st['arrive']) >= tau0
        look = ng & ((net.occ >= cfg['occ_frac'] * net.occ.max()) if B else True)
        if used >= 1 and settled[look].all(): return dict(ticks=used, deadline=False, lamps=lamps, flips=flips)
        if used >= D: return dict(ticks=used, deadline=True, lamps=lamps, flips=flips)


def new_state(NS):
    return dict(hist=[], origin=np.zeros(NS, int), arrive=np.zeros(NS, int), T=0)


# ---------------- one episode ----------------
def episode(room, g, s0, L, kind, agent, cfg, P_model, tab, seed):
    """agent: dict(type='net'|'clock'|'vi_model'|'vi_true', A, B, C, D or budget). Returns per-episode record."""
    rng = np.random.default_rng(seed); world = World(room, cfg); bel = Belief(room, cfg, P_model)
    g_cells = set(room.cells[k] for k in np.nonzero(g)[0]); gamma = cfg['gamma']; NS = room.NS
    pos = room.cells[s0]; t_change = int(np.ceil(L / 3)); limit = int(np.ceil(1.5 * L)) + 2
    idx_b, pr_b = tab.build(bel.obs, bel.Pcell())
    net = st = None
    if agent['type'] in ('net', 'clock'):
        net = MoveNet(idx_b, pr_b, g, cfg, np.random.default_rng(list(seed) + [1]), s0); st = new_state(NS)
    true_cache = {}; plan_cache = {}
    def true_q():
        key = (world.obs.tobytes(), world.lev.tobytes())
        if key not in true_cache:
            it, pt = tab.build(world.obs, world.P_true[world.lev[tuple(np.array(room.cells).T)]]); true_cache.clear()
            true_cache[key] = vi_disc(it, pt, g, gamma)[1]
        return true_cache[key]
    def model_q(idx, pr):
        key = pr.tobytes()[:0] + idx.tobytes() + pr.tobytes()
        if key not in plan_cache: plan_cache.clear(); plan_cache[key] = vi_disc(idx, pr, g, gamma)[1]
        return plan_cache[key]
    steps = 0; ticks = 0; loss_true = []; loss_plan = []; deadline_hits = 0; change = None; log = []; reached = False
    while True:
        s = room.sid[pos]
        if g[s]: reached = True; break
        if steps >= limit: break
        if steps == t_change:
            change = apply_change(kind, world, pos, g_cells, rng)
            path = bfs_path(world, pos, g_cells); Lrem = len(path) - 1 if path else L
            limit = steps + int(np.ceil(1.5 * Lrem)) + 2
        if change is not None and kind == 'drift' and steps > t_change: drift_step(world, rng)
        bel.see(world, pos)
        idx_n, pr_n = tab.build(bel.obs, bel.Pcell())
        rowchg = np.nonzero((np.abs(pr_n - pr_b) > 1e-9).any((1, 2)) | (idx_n != idx_b).any((1, 2)))[0]
        idx_b, pr_b = idx_n, pr_n
        info = {}
        if agent['type'] in ('net', 'clock'):
            A = agent['A']
            if not A:   # start from scratch every step
                net = MoveNet(idx_b, pr_b, g, cfg, np.random.default_rng(list(seed) + [2, steps]), s); st = new_state(NS); rowchg = np.array([], int)
            else:
                net.set_table(idx_b, pr_b)
            net.set_start(s)
            if agent['type'] == 'net':
                info = think(net, st, cfg, agent['D'], A, agent['B'], agent['C'], rowchg)
            else:
                for _ in range(agent['budget']): net.step()
                info = dict(ticks=agent['budget'], deadline=False)
            a = int(net.policy()[s])
        elif agent['type'] == 'vi_model':
            a = int(model_q(idx_b, pr_b)[s].argmax()); info = dict(ticks=0, deadline=False)
        else:
            a = int(true_q()[s].argmax()); info = dict(ticks=0, deadline=False)
        qt = true_q(); loss_true.append(float(qt[s].max() - qt[s, a]))
        qm = model_q(idx_b, pr_b); loss_plan.append(float(qm[s].max() - qm[s, a]))
        ticks += info['ticks']; deadline_hits += int(info.get('deadline', False))
        landed, mid = world.land(pos, a, rng)
        bel.feel(mid, landed)
        log.append(dict(s=int(s), a=a, ticks=info['ticks'], lamps=info.get('lamps'), flips=info.get('flips'), slip=bel.surprise[-1], h=bel.h))
        pos = landed; steps += 1
    k0 = t_change
    pre = np.mean(loss_true[:k0]) if k0 > 0 and len(loss_true) >= k0 else None
    rec_steps = None
    if pre is not None and len(loss_true) > k0:
        for i in range(k0, len(loss_true)):
            if np.mean(loss_true[i:i + 3]) <= pre + 1e-3: rec_steps = i - k0; break
    return dict(reached=reached, steps=steps, ticks=int(ticks), loss_true=float(np.mean(loss_true)) if loss_true else 0.0,
                loss_plan=float(np.mean(loss_plan)) if loss_plan else 0.0, deadline_frac=deadline_hits / max(steps, 1),
                recover=rec_steps, change=change, h=bel.h, log=log)


def problems(room, cfg, n_q, rng):
    out = []; tries = 0
    while len(out) < n_q and tries < 50 * n_q:
        tries += 1
        s0 = rng.integers(room.NS); gp = room.cells[rng.integers(room.NS)]; g = goal_set(room, gp)
        if g[s0]: continue
        L = bfs(room, s0, g)
        if L is None or L < cfg['min_L']: continue
        out.append((int(s0), g, int(L)))
    return out


def agents(cfg):
    n = cfg['n']; out = []
    for D in cfg['D_mult']:
        for A in (0, 1):
            for B in (0, 1):
                for C in (0, 1): out.append(dict(name=f'net_A{A}B{B}C{C}_D{D}', type='net', A=A, B=B, C=C, D=D * n))
    for b in cfg['clock_mult']:
        for A in (0, 1): out.append(dict(name=f'clock_A{A}_{b}', type='clock', A=A, budget=int(b * n)))
    out += [dict(name='vi_model', type='vi_model'), dict(name='vi_true', type='vi_true')]
    return out


CFG = dict(s11.CFG); CFG.update(mode='adapt', stop_rule='decision', fwd=True, consist=True, scale=True, Kper=1.0)
CFG.update(view=2, eps=0.3, D_mult=[2, 8, 32], clock_mult=[1, 2, 4, 8, 16, 32], kinds=['block', 'gust', 'drift'], reps=4)

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--rooms', default='1'); ap.add_argument('--size', type=int, default=16)
    ap.add_argument('--nq', type=int, default=2); ap.add_argument('--out', default='/tmp/s16'); ap.add_argument('--set', default='')
    ap.add_argument('--agents', default=''); ap.add_argument('--kinds', default='')
    a = ap.parse_args(); cfg = dict(CFG); cfg.update(s11.SIZE[a.size])
    if a.set: cfg.update(json.loads(a.set))
    cfg['gamma'] = 1 - 1 / (2 * cfg['n']); cfg['K'] = int(cfg['n'] * cfg['Kper'])
    net_nn = s9.train_nn(cfg, np.random.default_rng(0))
    Lv = len(cfg['levels']); P_model = softmax(net_nn.logits(np.eye(Lv))); P_model[P_model < cfg['p_floor']] = 0; P_model /= P_model.sum(-1, keepdims=True)
    AG = agents(cfg)
    if a.agents: AG = [x for x in AG if any(x['name'].startswith(p) for p in a.agents.split(','))]
    kinds = a.kinds.split(',') if a.kinds else cfg['kinds']
    os.makedirs(a.out, exist_ok=True)
    for r in [int(x) for x in a.rooms.split(',')]:
        room = WindRoom(r, cfg)
        P_true = np.stack([room.drift_prob(sg) for sg in cfg['levels']])
        width = int(max((P_model > 0).sum(-1).max(), (P_true > 1e-15).sum(-1).max()))
        tab = Tables(room, width)
        probs = problems(room, cfg, a.nq, np.random.default_rng(r + 7))
        for qi, (s0, g, L) in enumerate(probs, 1):
            for kind in kinds:
                for rep in range(cfg['reps']):
                    for ag in AG:
                        pf = os.path.join(a.out, f'n{a.size}_r{r}', kind, f'q{qi}_rep{rep}_{ag["name"]}.json')
                        if os.path.exists(pf): continue
                        t0 = time.time(); seed = [a.size, r, qi, rep, ['block', 'gust', 'drift'].index(kind)]
                        e = episode(room, g, s0, L, kind, ag, cfg, P_model, tab, seed); e['sec'] = time.time() - t0; e['L'] = L
                        os.makedirs(os.path.dirname(pf), exist_ok=True); json.dump(e, open(pf + '.tmp', 'w')); os.replace(pf + '.tmp', pf)
                        print(json.dumps(dict(r=r, q=qi, kind=kind, rep=rep, ag=ag['name'], ok=e['reached'], steps=e['steps'], ticks=e['ticks'], lt=round(e['loss_true'], 4), lp=round(e['loss_plan'], 4), dl=round(e['deadline_frac'], 2), sec=round(e['sec'], 1))), flush=True)
