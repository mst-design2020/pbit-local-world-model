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
from s12 import Net, exact_success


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
        self.mid = mid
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


def plan_change(kind, world, s0_cell, g_cells, L, rng):
    """Change defined by the problem only (same place and same step for every agent, PLAN_S16 v2).
    P0 = first shortest path from the start (wind ignored). Step = ceil(L/3). Place c = the cell 2/3 along P0.
    Returns dict(kind, step, applied, cells/rows..., Lp = shortest path length from the start in the changed world)."""
    P0 = bfs_path(world, s0_cell, g_cells); step = int(np.ceil(L / 3))
    out = dict(kind=kind, step=step, applied=False, Lp=int(L))
    if kind == 'none' or P0 is None or len(P0) < 3: return out
    i = int(round(2 * (len(P0) - 1) / 3)); c = P0[i]; out['c'] = list(map(int, c))
    if kind == 'block':
        cand = [(c[0] + a, c[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        for size in (cand, [c]):
            cells = [x for x in size if world._free(*x) and x != s0_cell and x not in g_cells]
            old = world.obs.copy()
            for x in cells: world.obs[x] = True
            p = bfs_path(world, s0_cell, g_cells); world.obs[:] = old
            if p is not None and cells:
                out.update(applied=True, cells=[list(map(int, x)) for x in cells], Lp=len(p) - 1); return out
        return out
    if kind == 'gust':
        a, b = P0[max(i - 1, 0)], P0[min(i + 1, len(P0) - 1)]
        horiz = abs(b[1] - a[1]) >= abs(b[0] - a[0])   # path moves along y -> band fixes y and spans x
        out.update(applied=True, horiz=bool(horiz)); return out
    if kind == 'drift': out.update(applied=True); return out
    raise ValueError(kind)


def apply_change(ch, world, pos):
    """Apply the planned change to the true world at its step. A rock cell under the agent stays free (recorded)."""
    if not ch['applied']: return
    if ch['kind'] == 'block':
        for x in ch['cells']:
            if tuple(x) == tuple(pos): ch['under_agent'] = True; continue
            world.obs[tuple(x)] = True
    elif ch['kind'] == 'gust':
        c = ch['c']
        if ch['horiz']: world.lev[:, max(c[1] - 1, 0):c[1] + 2] = world.L - 1
        else: world.lev[max(c[0] - 1, 0):c[0] + 2, :] = world.L - 1


def drift_step(world, rng):
    """Gradual change: each step, k = max(1, round(NS/(2n))) distinct cells move their wind level one up or down (half each);
    a cell at an end level does not move in that direction (no change)."""
    r = world.room; k = max(1, int(round(r.NS / (2 * r.n))))
    for j in rng.choice(r.NS, k, replace=False):
        c = r.cells[j]; v = world.lev[c] + rng.choice([-1, 1])
        if 0 <= v < world.L: world.lev[c] = v


# ---------------- the agent's model ----------------
class Belief:
    """Agent's model: known rocks (seen in a (2v+1)^2 window) and, per cell, probabilities over wind levels.
    Wind is not seen; it is inferred from where the agent was carried (discounted Bayes filter with a change probability).
    The change rate h is itself estimated from the evidence (running mean of the posterior change probability), not set by hand."""
    def __init__(self, room, cfg, P_model):
        self.room = room; self.obs = room.obs.copy(); L = len(cfg['levels']); self.L = L
        self.b = np.zeros((room.n, room.n, L)); self.b[np.arange(room.n)[:, None], np.arange(room.n)[None, :], room.lev] = 1.0
        self.P = P_model; self.view = cfg['view']; self.h_sum = 0.0; self.surprise = []
        # change-rate prior: 'map' counts the map given at the start as one no-change look per cell (Laplace on top);
        # 'half' starts at 1/2 (pilot 2: 18% false flags on the no-change course)
        self.h_n = room.NS if cfg['h_prior'] == 'map' else 0

    @property
    def h(self): return (self.h_sum + 1.0) / (self.h_n + 2.0)   # running mean of the change probability (Laplace start)

    def see(self, world, pos):
        v = self.view; n = self.room.n; x0, x1 = max(pos[0] - v, 0), min(pos[0] + v + 1, n); y0, y1 = max(pos[1] - v, 0), min(pos[1] + v + 1, n)
        new = self.obs[x0:x1, y0:y1] != world.obs[x0:x1, y0:y1]; self.obs[x0:x1, y0:y1] = world.obs[x0:x1, y0:y1]; return bool(new.any())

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
        return float(c)

    def Pcell(self):
        r = self.room; return np.einsum('kl,lo->ko', self.b[tuple(np.array(r.cells).T)], self.P)


# ---------------- the network with a replaceable table ----------------
class MoveNet(Net):
    def set_table(self, idx, pr):
        self.idx, self.pr = idx, pr; self.pr32 = pr.astype(np.float32)
        self.cdf = np.cumsum(pr, -1); self.cdf[..., -1] = 1.0

    def set_start(self, s):
        self.s0 = s; self.walk[:] = s; self.trips = 0; self.succ = 0

    # ---- s17 (plan v4): follow the variance and the trend-lag of the averages with the coefficients actually used ----
    def track_reset(self, zero=False):
        NS = self.NS; s2 = np.zeros(NS) if zero else self.m * (1 - self.m) / self.K
        self.Wm = s2.copy(); self.Ws = s2.copy(); self.Cms = s2.copy(); self.Wf = s2.copy()
        self.Gm = np.zeros(NS); self.Gs = np.zeros(NS); self.Gf = np.zeros(NS)
        # lag-1 correlation of the input, read from data with the same averaging length (x is correlated through the neighbours)
        v0 = self.m * (1 - self.m) / self.K; self.vx = v0.copy(); self.dx = 2 * v0; self.xprev = None

    def step(self):
        if not self.cfg.get('track'): return Net.step(self)
        if not hasattr(self, 'Wm'): self.track_reset()
        n = self.n.copy(); tau0 = self.cfg['tau0']
        s2 = self.m * (1 - self.m) / self.K   # input variance read from the present average
        a = 1.0 / n; b = 1.0 / np.maximum(n / 2, 1.0); f = 1.0 / tau0
        self.Wm = (1 - a) ** 2 * self.Wm + a * a * s2; self.Ws = (1 - b) ** 2 * self.Ws + b * b * s2
        self.Cms = (1 - a) * (1 - b) * self.Cms + a * b * s2; self.Wf = (1 - f) ** 2 * self.Wf + f * f * s2
        self.Gm = (1 - a) * (self.Gm + 1); self.Gs = (1 - b) * (self.Gs + 1); self.Gf = (1 - f) * (self.Gf + 1)
        r = Net.step(self)
        if self.xprev is not None:
            self.vx += ((self.x - self.m) ** 2 - self.vx) * a; self.dx += ((self.x - self.xprev) ** 2 - self.dx) * a
        self.xprev = self.x.copy()
        J = self.n == float(tau0)   # a jump inside step sets m = ms = mf and n = tau0 (otherwise n grows past tau0)
        self.Wm[J] = self.Wf[J]; self.Ws[J] = self.Wf[J]; self.Cms[J] = self.Wf[J]; self.Gm[J] = self.Gf[J]; self.Gs[J] = self.Gf[J]
        return r

    def resid(self):
        """Remaining movement of m (plan v4): lag of m from a linear trend, (ms - m) * Gm / (Gm - Gs), after taking off the
        size the difference has from noise alone, plus the noise of m itself. Not an upper bound on the error."""
        d = np.abs(self.ms - self.m); Wd = np.maximum(self.Wm + self.Ws - 2 * self.Cms, 0); Wm = self.Wm
        if self.cfg.get('corr', True):   # variance of a long average of an AR(1)-like input is (1+rho)/(1-rho) times the independent one
            infl = self.infl(); Wd = Wd * infl; Wm = Wm * infl
        fac = self.Gm / np.maximum(self.Gm - self.Gs, 1e-12)
        return fac * np.maximum(d - np.sqrt(2 / np.pi) * np.sqrt(Wd), 0) + np.sqrt(Wm)

    def infl(self):
        rho = np.clip(1 - self.dx / (2 * np.maximum(self.vx, 1e-300)), 0, 1 - 1e-9)
        return (1 + rho) / (1 - rho)

    def qread(self):
        """Action read from the network's own values: argmax_a sum_j P(j|s,a) m(j)."""
        return (self.pr * self.m[self.idx]).sum(-1).argmax(-1)


def think(net, st, cfg, D, B, C, flagged):
    """Run the network for one agent step until the stopping rule fires or D ticks. st: wave bookkeeping kept with the network.
    flagged: states whose rows changed in a way the agent believes (c > 1/2, or a newly seen rock): their averaging is reset."""
    tau0 = cfg['tau0']; gamma = cfg['gamma']; g = net.g; ng = ~g; NS = net.NS
    gt = cfg.get('thr_gamma', gamma)   # s17 size test: e01fix keeps the threshold of the size it was tuned on
    thr = cfg['eps'] * (1 - gt) / (2 * gt)
    if len(flagged):
        net.n[flagged] = float(tau0)
        st['origin'][flagged] = st['T'] + 1; st['arrive'][flagged] = st['T'] + 1
    flips = 0; used = 0
    while True:
        prev_dec = net.dec_prev.copy() if net.dec_prev is not None else None
        net.step(); used += 1; st['T'] += 1; T = st['T']
        st['hist'].append(net.m.copy())
        if len(st['hist']) > tau0 + 1: st['hist'].pop(0)
        if prev_dec is not None: flips += int(((net.dec_prev != prev_dec) & ng).sum())
        if cfg.get('stop') == 'resid':   # s17 plan v4: remaining movement of each state's average
            th = cfg['delta'] * net.m * (D / max(D - (used - 1), 1) if C else 1.0)
            U = (net.resid() > th) & ng
        elif len(st['hist']) >= tau0 + 1:
            chg = np.abs(st['hist'][-1] - st['hist'][0])
            th = thr * net.m * (D / max(D - (used - 1), 1) if C else 1.0)   # C: eps * D / max(D - t, 1), t = 0..D-1
            U = (chg > th) & ng
        else:
            U = ng.copy()
        st['origin'][U] = T; st['arrive'][U] = T
        # 'still changing' wave: one hop upstream per tick along the read-out action (Dijkstra-Scholten-like termination)
        dec = net.qread() if cfg.get('read') == 'q' else net.cnt.argmax(-1); succ_origin = st['origin'][net.idx[np.arange(NS), dec]].max(-1)
        newer = succ_origin > st['origin']; st['origin'][newer] = succ_origin[newer]; st['arrive'][newer] = T
        settled = (T - st['arrive']) >= tau0
        look = ng & ((net.occ >= cfg['occ_frac'] * net.occ.max()) if B else True)
        done = settled[look].all()
        if done or used >= D:
            unl = ng & ~look
            st['last'] = dict(look=look, settled=settled, by_rule=bool(done))   # for the diagnostics (diag), read only
            return dict(ticks=used, deadline=not done, flips=flips,
                        missed=float((~settled & unl).sum() / max(unl.sum(), 1)) if B else 0.0)


def new_state(NS):
    return dict(hist=[], origin=np.zeros(NS, int), arrive=np.zeros(NS, int), T=0)


def warmup(idx, pr, g, cfg, seed, s0):
    """Pre-start warm-up, the same for every network agent: run from scratch until the rule fires (cap max_warm)."""
    net = MoveNet(idx, pr, g, cfg, np.random.default_rng(seed), s0); st = new_state(len(g))
    info = think(net, st, cfg, cfg['max_warm'], 0, 0, np.array([], int))
    return net, st, info


def need_gap(net, qm, idx, pr, g, s, Hr):
    """need(x): expected visits within Hr steps from s under the model-greedy policy; gap(x): model regret of the read-out action."""
    NS = len(g); ar = np.arange(NS); pol_m = qm.argmax(-1)
    ii = idx[ar, pol_m]; pp = pr[ar, pol_m]; d = np.zeros(NS); d[s] = 1.0; need = np.zeros(NS)
    for _ in range(max(Hr, 1)):
        need += d; d = np.bincount(ii.ravel(), weights=(d[:, None] * pp).ravel(), minlength=NS); d[g] = 0.0
    dec = net.cnt.argmax(-1); gap = qm.max(-1) - qm[ar, dec]; gap[g] = 0.0
    return need, gap


def need_of(qm, idx, pr, g, s, Hr):
    """Expected visits within Hr steps from s under the model-greedy policy (same as need in need_gap)."""
    NS = len(g); ar = np.arange(NS); pol_m = qm.argmax(-1)
    ii = idx[ar, pol_m]; pp = pr[ar, pol_m]; d = np.zeros(NS); d[s] = 1.0; need = np.zeros(NS)
    for _ in range(max(Hr, 1)):
        need += d; d = np.bincount(ii.ravel(), weights=(d[:, None] * pp).ravel(), minlength=NS); d[g] = 0.0
    return need


def gap_qread(net, qm, g):
    """Model regret if the action were read from the network's own values, argmax_a sum_j P(j|s,a) m(j), instead of the action counts."""
    ar = np.arange(len(g)); dq = (net.pr * net.m[net.idx]).sum(-1).argmax(-1); gap = qm.max(-1) - qm[ar, dq]; gap[g] = 0.0
    return gap


def release(snap, qm, idx, pr, g, s, Hr, cfg):
    """Stop-release test (12-10 review): copies of the network exactly as it was when this step's thinking ended
    (replicas, averages, lengths, action counts, RNG state) run on for +n, +4n, +16n more ticks with no stopping rule.
    The weights need(x) are fixed at the stopping moment. Returns the need-weighted gap for +0, +n, +4n, +16n. Read only."""
    import copy
    need, gap0 = need_gap(snap, qm, idx, pr, g, s, Hr); out = [float((need * gap0).sum())]; n = cfg['n']
    outq = [float((need * gap_qread(snap, qm, g)).sum())]
    for extra in (n, 4 * n, 16 * n):
        net = copy.deepcopy(snap)
        for _ in range(extra): net.step()
        out.append(float((need * need_gap(net, qm, idx, pr, g, s, Hr)[1]).sum())); outq.append(float((need * gap_qread(net, qm, g)).sum()))
    if cfg.get('release_lowT'):   # same +16n, but the action-sampling temperature c*se of the network is divided by 4
        net = copy.deepcopy(snap); net.cfg = dict(net.cfg); net.cfg['c'] = net.cfg['c'] / 4
        for _ in range(16 * n): net.step()
        outq.append(float((need * need_gap(net, qm, idx, pr, g, s, Hr)[1]).sum()))
    return out + outq   # [counts read-out at +0,+n,+4n,+16n] + [value read-out at the same points] (+ [low temperature +16n])


def diagnose(net, st, qm, idx, pr, g, s, Hr):
    """Where the network's remaining planning error sits (12-10, before changing the network). Read only.
    need(x) = expected visits to x within the remaining Hr steps from s under the exact planner on the agent's own table
    (model-greedy policy). gap(x) = model-table regret of the network's read-out action at x. Each state's need x gap is
    put in exactly one bin: outside the B check set (look), not settled when the step ended, or settled. Settled ones are
    split by whether some successor through ANY action changed later than the state's recorded change time (the
    all-action wave would still call it changing; the read-out-only wave did not)."""
    NS = len(g); ar = np.arange(NS); pol_m = qm.argmax(-1)
    ii = idx[ar, pol_m]; pp = pr[ar, pol_m]; d = np.zeros(NS); d[s] = 1.0; need = np.zeros(NS)
    for _ in range(max(Hr, 1)):
        need += d; d = np.bincount(ii.ravel(), weights=(d[:, None] * pp).ravel(), minlength=NS); d[g] = 0.0
    dec = net.cnt.argmax(-1); gap = qm.max(-1) - qm[ar, dec]; gap[g] = 0.0; w = need * gap
    lk = st['last']['look']; se = st['last']['settled']; org = st['origin']
    succ_all = np.where(pr > 0, org[idx], -1).reshape(NS, -1).max(-1)
    wave_miss = se & (succ_all > org)
    tot = float(w.sum())
    return dict(d_tot=tot, d_out=float(w[~lk].sum()), d_unset=float(w[lk & ~se].sum()), d_set=float(w[lk & se].sum()),
                d_set_wave=float(w[lk & se & wave_miss].sum()), d_need_out=float(need[~lk & ~g].sum() / max(need[~g].sum(), 1e-12)),
                d_by_rule=int(st['last']['by_rule']), d_err=float((need * np.abs(net.m - qm.max(-1))).sum() / max(need.sum(), 1e-12)))


# ---------------- one episode ----------------
def episode(room, g, s0, L, kind, agent, cfg, P_model, tab, seeds, warm=None):
    """agent: dict(type='net'|'clock'|'vi_model'|'vi_true', A, B, C, D or budget).
    seeds: dict of separate streams: world (change place is fixed by the problem; this drives landing noise and drift), net.
    warm: (net, st, info) from warmup(), deep-copied here; used by agents with A on."""
    import copy
    if agent.get('cfg'): cfg = dict(cfg, **agent['cfg'])   # s17: per-agent stopping rule / read-out
    rngw = np.random.default_rng(seeds['world']); world = World(room, cfg)
    # split_rng (12-10 review): the gradual change draws from its own stream, so the agent's landings cannot shift it
    rngd = np.random.default_rng(list(seeds['world']) + [9]) if cfg.get('split_rng') else rngw
    bel = cfg.get('belief_cls', Belief)(room, cfg, P_model)   # s17 swaps the gauges; default unchanged
    g_cells = set(room.cells[k] for k in np.nonzero(g)[0]); gamma = cfg['gamma']; NS = room.NS
    pos = room.cells[s0]
    ch = plan_change(kind, world, pos, g_cells, L, rngw); t_change = ch['step']
    H = int(np.ceil(1.5 * ch['Lp'])) + 2
    idx_b, pr_b = tab.build(bel.obs, bel.Pcell())
    net = st = None; warm_ticks = 0
    A = agent.get('A', 0)
    if agent['type'] in ('net', 'clock') and A:
        net, st, winfo = copy.deepcopy(warm); warm_ticks = winfo['ticks']
    true_cache = {}; plan_cache = {}
    def true_q():
        key = (world.obs.tobytes(), world.lev.tobytes())
        if key not in true_cache:
            it, pt = tab.build(world.obs, world.P_true[world.lev[tuple(np.array(room.cells).T)]]); true_cache.clear()
            true_cache[key] = vi_disc(it, pt, g, gamma)[1]
        return true_cache[key]
    tt_cache = {}
    def true_tab():
        key = (world.obs.tobytes(), world.lev.tobytes())
        if key not in tt_cache:
            tt_cache.clear(); tt_cache[key] = tab.build(world.obs, world.P_true[world.lev[tuple(np.array(room.cells).T)]])
        return tt_cache[key]
    def model_q(idx, pr):
        key = idx.tobytes() + pr.tobytes()
        if key not in plan_cache: plan_cache.clear(); plan_cache[key] = vi_disc(idx, pr, g, gamma)[1]
        return plan_cache[key]
    steps = 0; ticks = 0; loss_true = []; loss_plan = []; deadline_hits = 0; log = []; reached = False
    psucc = []; loss_know = []; agree = []; psucc0_init = None; first_flag = None; flags_total = 0; flags_before = 0; missed = []
    pending_cells = set(); new_rock = False; bank = 0
    while True:
        s = room.sid[pos]
        if g[s]: reached = True; break
        if steps >= H or steps >= cfg.get('stop_after', 10 ** 9): break
        if steps == t_change: apply_change(ch, world, pos)
        if kind == 'drift' and ch['applied'] and steps > t_change: drift_step(world, rngd)
        new_rock = bel.see(world, pos) or new_rock
        idx_n, pr_n = tab.build(bel.obs, bel.Pcell()); mid_n = tab.mid
        # flags: rows whose after-action cell had c > 1/2 since the last step, and rows whose destinations changed by a newly seen rock
        fl = np.zeros(NS, bool)
        if pending_cells:
            pc = np.zeros(NS, bool); pc[list(pending_cells)] = True; fl |= pc[mid_n].any(-1)
        if new_rock: fl |= (idx_n != idx_b).any((1, 2))
        fl &= ~g; flagged = np.nonzero(fl)[0]; pending_cells = set(); new_rock = False
        if len(flagged):
            flags_total += 1
            if steps < t_change or kind == 'none': flags_before += 1
            elif first_flag is None: first_flag = steps
        idx_b, pr_b = idx_n, pr_n
        info = {}
        if agent['type'] in ('net', 'clock'):
            if not A:   # start from scratch every step
                net = MoveNet(idx_b, pr_b, g, cfg, np.random.default_rng(list(seeds['net']) + [steps]), s); st = new_state(NS); flagged = np.array([], int)
            else:
                net.set_table(idx_b, pr_b)
            net.set_start(s)
            if agent['type'] == 'net':
                D_eff = agent['D'] + (bank if (agent.get('bank') and len(flagged)) else 0)   # s17: saved ticks spent on a flag step
                info = think(net, st, cfg, D_eff, agent['B'], agent['C'], flagged); missed.append(info['missed'])
                if agent.get('bank'): bank = max(bank + agent['D'] - info['ticks'], 0)
            else:
                for _ in range(agent['budget']): net.step()
                info = dict(ticks=agent['budget'], deadline=False)
            pol = net.qread() if cfg.get('read') == 'q' else net.policy()
            snap = net   # release() deep-copies it; the episode's own network is not advanced by the test
        elif agent['type'] == 'vi_model':
            pol = model_q(idx_b, pr_b).argmax(-1); info = dict(ticks=0, deadline=False)
        else:
            pol = true_q().argmax(-1); info = dict(ticks=0, deadline=False)
        a = int(pol[s])
        # supplementary (added 12-10, not a decision measure): probability of reaching the goal within the remaining steps
        # if the current policy were followed in the current true world, computed from the table (no landing luck)
        it_, pt_ = true_tab(); psucc.append(exact_success(pol, it_, pt_, g, s, H - steps))
        qt = true_q(); loss_true.append(float(qt[s].max() - qt[s, a]))
        qm = model_q(idx_b, pr_b); loss_plan.append(float(qm[s].max() - qm[s, a]))
        # 12-10 review: at the same state and time, the true-world loss of the action an exact planner on the agent's own model
        # would take (what not knowing the change costs by itself); loss_true minus this is the extra cost of the network's planning
        loss_know.append(float(qt[s].max() - qt[s, int(qm[s].argmax())]))
        agree.append(int(a == int(qm[s].argmax())))   # same action as the exact planner on the agent's own model
        if steps == 0:   # horizon from the start-world shortest path L, the same for every kind of change (2nd review)
            psucc0_init = exact_success(pol, it_, pt_, g, s, int(np.ceil(1.5 * L)) + 2)
        ticks += info['ticks']; deadline_hits += int(info.get('deadline', False))
        landed, mid = world.land(pos, a, rngw)
        c = bel.feel(mid, landed)
        if c > 0.5: pending_cells.add(int(room.sid[mid]))
        pending_cells.update(getattr(bel, 'extra_flags', []))   # s17 gauges (empty for the s16 Belief)
        lg = dict(s=int(s), a=a, ticks=info['ticks'], flag=int(len(flagged)), flips=info.get('flips'), slip=bel.surprise[-1], c=c, agree=agree[-1])
        if cfg.get('diag') and agent['type'] == 'net': lg.update(diagnose(net, st, qm, idx_b, pr_b, g, s, H - steps))
        if cfg.get('s17log'):   # s17 main measure: need-weighted model regret of the action read out at every state, and Bellman residual
            need = need_of(qm, idx_b, pr_b, g, s, H - steps)
            arr = np.arange(NS); gap = qm.max(-1) - qm[arr, pol]; gap[g] = 0.0; lg['err'] = float((need * gap).sum())
            if net is not None:
                Tm = gamma * (pr_b * net.m[idx_b]).sum(-1).max(-1); br_ = np.abs(Tm - net.m); br_[g] = 0.0
                lg['bres'] = float((need * br_).sum() / max(need.sum(), 1e-12))
            lg['dl'] = int(bool(info.get('deadline', False))); lg['bank'] = int(bank)
        if cfg.get('release') and agent['type'] == 'net' and (len(flagged) or (steps < t_change and st['last']['by_rule'])):
            lg['rel'] = release(snap, qm, idx_b, pr_b, g, s, H - steps, cfg); lg['rel_by_rule'] = int(st['last']['by_rule'])
        log.append(lg)
        pos = landed; steps += 1
    k0 = t_change
    pre = float(np.mean(loss_true[:k0])) if 0 < k0 <= len(loss_true) else None
    def recover(frm):
        if pre is None or frm is None: return None
        for i in range(frm, len(loss_true) - 2):
            if np.mean(loss_true[i:i + 3]) <= pre + 1e-3: return i - frm
        return None
    return dict(reached=reached, steps=steps, H=H, ticks=int(ticks), warm_ticks=int(warm_ticks),
                loss_true=float(np.mean(loss_true)) if loss_true else 0.0, loss_plan=float(np.mean(loss_plan)) if loss_plan else 0.0,
                deadline_frac=deadline_hits / max(steps, 1), detect=(first_flag - k0) if first_flag is not None else None,
                recover_change=recover(k0), recover_detect=recover(first_flag), flags=flags_total, flags_false=flags_before,
                missed=float(np.mean(missed)) if missed else 0.0, psucc=float(np.mean(psucc)) if psucc else None,
                # 12-10 review: psucc above is a mean over steps (each with its own remaining horizon), not a start value.
                # psucc0 = probability of reaching the goal within H steps from the start, with the start policy, in the true
                # world as it is at the start (the planned change not included); ticks_total includes the pre-start warm-up
                # names after the 2nd review: psucc0 = start policy frozen for H steps (H from the changed world's path);
                # psucc0_frozen_init = the same with H0 from the start world's path (comparable across kinds);
                # loss_know = true-world regret of the model-greedy action; loss_true - loss_know is signed (network vs model-greedy)
                psucc0=psucc[0] if psucc else None, psucc0_frozen_init=psucc0_init, ticks_total=int(ticks + warm_ticks),
                loss_know=float(np.mean(loss_know)) if loss_know else 0.0, agree_model=float(np.mean(agree)) if agree else None,
                psucc_change3=psucc[t_change + 3] if len(psucc) > t_change + 3 else None,
                psucc_change=psucc[t_change] if len(psucc) > t_change else None, change=ch, h=bel.h, log=log)


def problems(room, cfg, n_q, rng):
    out = []; tries = 0
    while len(out) < n_q and tries < 50 * n_q:
        tries += 1
        s0 = rng.integers(room.NS); gp = room.cells[rng.integers(room.NS)]; g = goal_set(room, gp)
        if g[s0]: continue
        L = bfs(room, s0, g)
        if L is None or L < max(cfg['min_L'], cfg['min_L_mult'] * room.n): continue   # long courses: shortest path >= one side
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


KINDS = ['block', 'gust', 'drift', 'none']
CFG = dict(s11.CFG); CFG.update(mode='adapt', stop_rule='decision', fwd=True, consist=True, scale=True, Kper=1.0)
CFG.update(view=2, eps=0.3, D_mult=[2, 8, 32], clock_mult=[1, 2, 4, 8, 16, 32], kinds=KINDS, reps=4, max_warm=4096, min_L_mult=1.0, h_prior='map')

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--rooms', default='1'); ap.add_argument('--size', type=int, default=16)
    ap.add_argument('--nq', type=int, default=2); ap.add_argument('--qfrom', type=int, default=1); ap.add_argument('--out', default='/tmp/s16')
    ap.add_argument('--set', default=''); ap.add_argument('--gauge', default=''); ap.add_argument('--agents', default=''); ap.add_argument('--kinds', default='')
    a = ap.parse_args(); cfg = dict(CFG); cfg.update(s11.SIZE[a.size])
    if a.set: cfg.update(json.loads(a.set))
    if a.gauge:   # s17 gauges (B: accumulated surprise, AB: plus neighbourhood pooling)
        import s17; cfg.update(gauge=a.gauge, belief_cls=s17.GaugeBelief)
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
        probs = problems(room, cfg, a.qfrom + a.nq - 1, np.random.default_rng(r + 7))
        for qi, (s0, g, L) in list(enumerate(probs, 1))[a.qfrom - 1:]:
            for rep in range(cfg['reps']):
                warm = None   # the warm-up does not depend on the kind of change: one per (problem, repeat), shared by all A-on agents
                for kind in kinds:
                    for ag in AG:
                        pf = os.path.join(a.out, f'n{a.size}_r{r}', kind, f'q{qi}_rep{rep}_{ag["name"]}.json')
                        if os.path.exists(pf): continue
                        if ag.get('A') and warm is None:
                            idx0, pr0 = tab.build(room.obs, Belief(room, cfg, P_model).Pcell()); t0 = time.time()
                            warm = warmup(idx0, pr0, g, cfg, [a.size, r, qi, rep, 3], s0); print(json.dumps(dict(r=r, q=qi, rep=rep, warm=warm[2]['ticks'], warm_deadline=warm[2]['deadline'], sec=round(time.time() - t0, 1))), flush=True)
                        t0 = time.time()
                        seeds = dict(world=[a.size, r, qi, rep, 1, KINDS.index(kind)], net=[a.size, r, qi, rep, 2, KINDS.index(kind)])
                        e = episode(room, g, s0, L, kind, ag, cfg, P_model, tab, seeds, warm); e['sec'] = time.time() - t0; e['L'] = L
                        os.makedirs(os.path.dirname(pf), exist_ok=True); tmp = f'{pf}.{os.getpid()}.tmp'; json.dump(e, open(tmp, 'w')); os.replace(tmp, pf)
                        print(json.dumps(dict(r=r, q=qi, kind=kind, rep=rep, ag=ag['name'], ok=e['reached'], steps=e['steps'], ticks=e['ticks'], lt=round(e['loss_true'], 4), lp=round(e['loss_plan'], 4), dl=round(e['deadline_frac'], 2), det=e['detect'], fa=e['flags_false'], sec=round(e['sec'], 1))), flush=True)
