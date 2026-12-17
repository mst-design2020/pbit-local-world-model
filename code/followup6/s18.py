# s18 (2026-12-17): priority-weighted stochastic update scheduling for the follow-up 5 network (plans/PLAN_S18.md).
# The network of follow-up 5 updates the K replica p-bits of every state on every tick. Here, on each tick, the replicas of
# state s are updated with probability u_s and otherwise keep their values (their averages, lengths and action counts are
# also kept). u_s is set from a priority w_s built from time averages; the mean of u_s over the non-goal states is a fixed
# budget B (water-filling). Everything else (tables, change filter, the reset of the averaging length on a flag, the
# read-out) is the follow-up 5 code, unchanged and the same for every method.
import sys, os, json, time, copy, heapq, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../followup5')); sys.path.insert(0, os.path.join(HERE, '../followup4'))
sys.path.insert(0, os.path.join(HERE, '../followup3'))
import s16, s11, s9
from s16 import Tables, World, Belief, MoveNet, bfs_path, warmup
from s9 import WindRoom, goal_set, bfs, softmax
from s10 import vi_disc
from s12 import exact_success

# ---------------- update rates ----------------
def rates(w, B, u_min, active):
    """u = u_min + (1 - u_min) * min(1, lam * w) on the active (non-goal) states, with lam solved so that mean(u) = B.
    If the positive weights cannot absorb the budget, the remainder is spread evenly over the zero-weight states."""
    u = np.zeros(len(w)); wa = np.maximum(w[active], 0.0); N = len(wa)
    if B >= 1.0: u[active] = 1.0; return u
    beta = (B - u_min) / (1 - u_min)                      # mean of min(1, lam*w) needed
    pos = wa > 0; npos = int(pos.sum())
    if npos == 0: x = np.full(N, beta)
    elif npos < beta * N:                                  # all positive states at 1, the rest share what is left
        x = np.where(pos, 1.0, (beta * N - npos) / max(N - npos, 1))
    else:
        lo, hi = 0.0, 1.0 / wa[pos].min()
        for _ in range(60):
            lam = 0.5 * (lo + hi)
            if np.minimum(1.0, lam * wa).mean() > beta: hi = lam
            else: lo = lam
        x = np.minimum(1.0, 0.5 * (lo + hi) * wa)
    u[active] = u_min + (1 - u_min) * x
    return u


import s12
_net_step_full = s12.Net.step

def _net_step(self):
    """s12.Net.step, computing only the states on this tick's mask (self._S, goal states included) and the states the
    forward rollouts stand on. Random numbers are drawn with the full shapes, so the streams stay as in the full step.
    With every state on the mask it is the same computation as s12.Net.step."""
    S = getattr(self, '_S', None)
    if S is None: return _net_step_full(self)
    from s9 import NA
    c = self.cfg; idx, pr, g, rng, K, NS = self.idx, self.pr, self.g, self.rng, self.K, self.NS
    gamma = c['gamma']; tau0 = c['tau0']; m, n = self.m, self.n
    R = np.union1d(S, self.walk)                                   # rows whose action is needed this tick
    Q = (pr[R] * m[idx[R]]).sum(-1)
    se = np.sqrt((Q * (1 - Q) + 1.0 / (K * n[R][:, None])) / (K * n[R][:, None])).mean(-1, keepdims=True)
    se_b = np.zeros(NS); se_b[R] = se[:, 0]
    T = c['c'] * se
    z = (Q - Q.max(-1, keepdims=True)) / T; p_a = np.exp(z); p_a /= p_a.sum(-1, keepdims=True)
    uu = rng.random((NS, 1)); a = np.zeros(NS, int); a[R] = np.minimum((uu[R] > p_a.cumsum(-1)).sum(-1), NA - 1)
    aS = a[S]; ii = idx[S, aS]; pp = self.pr32[S, aS]
    p = gamma * np.einsum('sj,ksj->ks', pp, self.w.astype(np.float32)[:, ii])
    draw = rng.random((K, NS)); self.w[:, S] = draw[:, S] < p; self.w[:, g] = True
    x = self.w.mean(0); self.x = x
    xs = x[S]; nS = n[S]
    m[S] += (xs - m[S]) / nS; self.mf[S] += (xs - self.mf[S]) / tau0; m[g] = 1; self.mf[g] = 1
    self.ms[S] += (xs - self.ms[S]) / np.maximum(nS / 2, 1.0); self.ms[g] = 1
    mfS = self.mf[S]; sem_f = np.sqrt((mfS * (1 - mfS) + 1.0 / (K * tau0)) / (K * tau0))
    zz = np.sqrt(2 * np.log(np.maximum(nS, 2.0) * NS)) + c['z']
    jump = np.abs(mfS - m[S]) > zz * sem_f
    nS = np.where(jump, float(tau0), np.minimum(nS + 1, c['n_max'])); n[S] = nS; self.n = n
    Sj = S[jump]; m[Sj] = self.mf[Sj]; self.ms[Sj] = self.mf[Sj]
    Wl = np.minimum(nS, c['W'])[:, None]
    self.cnt[S] *= (1 - 1.0 / Wl); self.cnt[S, aS] += 1
    self.t += 1; t = self.t
    walk = self.walk; aw = a[walk]; u2 = rng.random(K)
    j = np.minimum((u2[:, None] > self.cdf[walk, aw]).sum(-1), self.cdf.shape[-1] - 1)
    walk = idx[walk, aw, j]
    endt = g[walk] | (rng.random(K) > gamma)
    self.trips += int(endt.sum()); self.succ += int(g[walk].sum())
    walk = np.where(endt, self.s0, walk)
    hit = np.bincount(walk, minlength=NS) / K
    self.occ += (hit - self.occ) / min(t + 1, c['occ_tau'])
    dec = self.cnt.argmax(-1)
    if self.dec_prev is not None and t > 1:
        ch = (dec != self.dec_prev) & ~g
        if ch.any():
            Ci = np.nonzero(ch)[0]; Qn = (pr[Ci] * m[idx[Ci]]).sum(-1)
            gain = Qn[np.arange(len(Ci)), dec[Ci]] - Qn[np.arange(len(Ci)), self.dec_prev[Ci]]
            sb = se_b[Ci]
            meaningful = (np.abs(gain) > sb) & (self.occ[Ci] >= c['occ_frac'] * self.occ.max())
            if meaningful.any():
                self.last = t; self.trips = 0; self.succ = 0; walk[:] = self.s0
    self.walk = walk; self.dec_prev = dec

s16.Net.step = _net_step   # s16.MoveNet.step calls Net.step(self); with no mask set (self._S None) it is the original


class MaskNet(MoveNet):
    """The follow-up 5 network; a state whose mask is off on a tick keeps every per-state quantity of that tick."""
    KEEP_S = ('m', 'mf', 'ms', 'n', 'Wm', 'Ws', 'Cms', 'Wf', 'Gm', 'Gs', 'Gf', 'vx', 'dx')

    def step_mask(self, mask):
        if mask is None or mask.all(): self._S = None; MoveNet.step(self); return
        keep = ~mask
        if not hasattr(self, 'Wm') and self.cfg.get('track'): self.track_reset()
        old = {k: getattr(self, k)[keep].copy() for k in self.KEEP_S if hasattr(self, k)}
        xp_old = self.xprev[keep].copy() if getattr(self, 'xprev', None) is not None else None
        self._S = np.nonzero(mask)[0]
        try: MoveNet.step(self)
        finally: self._S = None
        for k, v in old.items(): getattr(self, k)[keep] = v
        if xp_old is not None: self.xprev[keep] = xp_old


# ---------------- prioritized sweeping (software reference) ----------------
class PSweep:
    """Prioritized sweeping (Moore & Atkeson 1993) on the agent's own table, values = discounted reach probability
    (the same quantity the network estimates). Kept between steps (warm). Budget counted in backups."""
    def __init__(self, idx, pr, g, gamma, v0):
        self.g, self.gamma = g, gamma; self.v = v0.copy(); self.set_table(idx, pr, None)

    def set_table(self, idx, pr, changed):
        self.idx, self.pr = idx, pr; NS = len(self.g)
        # predecessors: s -> j through some action with p > 0 (max probability kept for the priority)
        rows = np.repeat(np.arange(NS), idx.shape[1] * idx.shape[2]); js = idx.reshape(-1); ps = pr.reshape(-1); k = ps > 0
        self.pred = [[] for _ in range(NS)]; best = {}
        for s, j, p in zip(rows[k], js[k], ps[k]):
            key = (int(j), int(s)); best[key] = max(best.get(key, 0.0), float(p))
        for (j, s), p in best.items(): self.pred[j].append((s, p))
        self.heap = []; self.ops = 0
        seed = np.arange(NS) if changed is None else changed
        for s in seed: self._push(int(s), self._res(int(s)))

    def _q(self, s): return self.gamma * (self.pr[s] * self.v[self.idx[s]]).sum(-1)
    def _res(self, s): return 0.0 if self.g[s] else abs(self._q(s).max() - self.v[s])
    def _push(self, s, p):
        if p > 1e-12: heapq.heappush(self.heap, (-p, s)); self.ops += 1

    def run(self, budget):
        used = 0
        while self.heap and used < budget:
            _, s = heapq.heappop(self.heap); self.ops += 1
            if self.g[s]: continue
            nv = self._q(s).max(); dv = abs(nv - self.v[s]); self.v[s] = nv; used += 1
            if dv > 1e-12:
                for sp, p in self.pred[s]: self._push(sp, self.gamma * p * dv)
        return used

    def policy(self):
        return (self.gamma * (self.pr * self.v[self.idx]).sum(-1)).argmax(-1)


# ---------------- courses ----------------
def plan_course(kind, world, s0_cell, g_cells, L, cfg):
    """Same place rule as follow-up 5 (cell c at 2/3 of the first shortest path P0, step ceil(L/3)).
    gust_detour: a 3-wide band of the strongest wind, half a side long, centred on c and crossing P0 (a way round can exist).
    block: the follow-up 5 block (3x3 rocks at c, the goal stays reachable).
    mild: the wind level of the 3x3 patch at c moves one step (up, or down at the top level)."""
    P0 = bfs_path(world, s0_cell, g_cells); step = int(np.ceil(L / 3)); n = world.room.n
    out = dict(kind=kind, step=step, applied=False, Lp=int(L), cells=[], levs=[])
    if kind == 'none' or P0 is None or len(P0) < 3: return out
    i = int(round(2 * (len(P0) - 1) / 3)); c = P0[i]; out['c'] = list(map(int, c))
    if kind == 'block':
        ch = s16.plan_change('block', world, s0_cell, g_cells, L, None); ch.setdefault('cells', []); ch['levs'] = []; return ch
    free = lambda x: 0 <= x[0] < n and 0 <= x[1] < n and not world.obs[x]
    if kind == 'gust_detour':
        a, b = P0[max(i - 1, 0)], P0[min(i + 1, len(P0) - 1)]
        horiz = abs(b[1] - a[1]) >= abs(b[0] - a[0])      # path moves along y -> band fixes y, spans x
        half = n // 4
        if horiz: cells = [(x, y) for x in range(c[0] - half, c[0] + half) for y in range(c[1] - 1, c[1] + 2)]
        else: cells = [(x, y) for x in range(c[0] - 1, c[0] + 2) for y in range(c[1] - half, c[1] + half)]
        cells = [x for x in cells if free(x)]; top = world.L - 1
        out.update(applied=bool(cells), cells=[list(map(int, x)) for x in cells], levs=[top] * len(cells)); return out
    if kind == 'mild':
        cells = [x for x in [(c[0] + a, c[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)] if free(x)]
        levs = [int(world.lev[x] + 1) if world.lev[x] < world.L - 1 else int(world.lev[x] - 1) for x in cells]
        out.update(applied=bool(cells), cells=[list(map(int, x)) for x in cells], levs=levs); return out
    raise ValueError(kind)


def apply_course(ch, world, pos):
    if not ch['applied']: return
    if ch['kind'] == 'block': s16.apply_change(ch, world, pos); return
    for x, l in zip(ch['cells'], ch['levs']): world.lev[tuple(x)] = l


def course_gain(room, cfg, tab, g, s0, L, kind):
    """Problem-defined value of knowing the change: in the changed world, reach probability (within H, from the start) of
    the policy optimal for the changed world minus that of the policy optimal for the unchanged world. Exact, no sampling."""
    world = World(room, cfg); g_cells = set(room.cells[k] for k in np.nonzero(g)[0]); gamma = cfg['gamma']
    cells_xy = tuple(np.array(room.cells).T)
    i0, p0 = tab.build(world.obs, world.P_true[world.lev[cells_xy]]); q0 = vi_disc(i0, p0, g, gamma)[1]
    ch = plan_course(kind, world, room.cells[s0], g_cells, L, cfg)
    if not ch['applied']: return None, ch
    apply_course(ch, world, (-1, -1))
    i1, p1 = tab.build(world.obs, world.P_true[world.lev[cells_xy]]); q1 = vi_disc(i1, p1, g, gamma)[1]
    H = int(np.ceil(1.5 * ch['Lp'])) + 2
    pol1 = q1.argmax(-1); pol0 = q0.argmax(-1)
    if kind == 'block':   # the old policy may walk into new rocks; the table of the changed world handles that
        pass
    return exact_success(pol1, i1, p1, g, s0, H) - exact_success(pol0, i1, p1, g, s0, H), ch


# ---------------- one episode ----------------
def episode(room, g, s0, L, kind, agent, cfg, P_model, tab, seeds, warm):
    """agent: dict(type='net'|'ps'|'vi_model'|'vi_true', prio=None|'c'|'cocc'|'rocc'|'crocc', B, u_min).
    Network agents: warm start (A on), D ticks per step, flagged rows get their averaging length reset (same for all)."""
    rngw = np.random.default_rng(seeds['world']); world = World(room, cfg); bel = Belief(room, cfg, P_model)
    rngm = np.random.default_rng(seeds['mask'])
    g_cells = set(room.cells[k] for k in np.nonzero(g)[0]); gamma = cfg['gamma']; NS = room.NS; ng = ~g
    pos = room.cells[s0]; ch = plan_course(kind, world, pos, g_cells, L, cfg); t_change = ch['step']
    H = int(np.ceil(1.5 * ch['Lp'])) + 2; D = cfg['D']; tau0 = cfg['tau0']
    idx_b, pr_b = tab.build(bel.obs, bel.Pcell()); cells_xy = tuple(np.array(room.cells).T)
    net = ps = None
    if agent['type'] == 'net': net = copy.deepcopy(warm[0]); net.__class__ = MaskNet
    if agent['type'] == 'ps': ps = PSweep(idx_b, pr_b, g, gamma, vi_disc(idx_b, pr_b, g, gamma)[0])
    ccell = np.zeros((room.n, room.n))                  # last posterior change probability felt at each cell
    tfelt = np.zeros((room.n, room.n))                  # step at which each cell was last felt (0 = never, counted from the start)
    changed_states = None
    tq = {}
    def true_tabq():
        key = (world.obs.tobytes(), world.lev.tobytes())
        if key not in tq:
            tq.clear(); it, pt = tab.build(world.obs, world.P_true[world.lev[cells_xy]]); tq[key] = (it, pt, vi_disc(it, pt, g, gamma)[1])
        return tq[key]
    mq = {}
    def model_q(idx, pr):
        key = idx.tobytes() + pr.tobytes()
        if key not in mq: mq.clear(); mq[key] = vi_disc(idx, pr, g, gamma)[1]
        return mq[key]
    steps = 0; reached = False; loss = []; psucc = []; upd = 0; upd_post = 0; ticks = 0; backups = 0; ps_ops = 0
    pending = set(); new_rock = False; upd_changed = 0.0; upd_other = 0.0; n_changed_ticks = 0; prio_evals = 0
    while True:
        s = room.sid[pos]
        if g[s]: reached = True; break
        if steps >= H: break
        if steps == t_change:
            apply_course(ch, world, pos)
            if ch['applied'] and ch['cells']:
                cc = np.zeros((room.n, room.n), bool)
                for x in ch['cells']: cc[tuple(x)] = True
                changed_states = cc[tab.cx[tab.mid], tab.cy[tab.mid]].any(-1) & ng   # rows whose after-action cell changed
        new_rock = bel.see(world, pos) or new_rock
        idx_n, pr_n = tab.build(bel.obs, bel.Pcell()); mid_n = tab.mid
        fl = np.zeros(NS, bool)
        if pending:
            pc = np.zeros(NS, bool); pc[list(pending)] = True; fl |= pc[mid_n].any(-1)
        if new_rock: fl |= (idx_n != idx_b).any((1, 2))
        fl &= ng; flagged = np.nonzero(fl)[0]
        rows_changed = np.nonzero(((idx_n != idx_b).any((1, 2)) | (np.abs(pr_n - pr_b) > 1e-12).any((1, 2))) & ng)[0]
        pending = set(); new_rock = False; idx_b, pr_b = idx_n, pr_n
        if agent['type'] == 'net':
            net.set_table(idx_b, pr_b); net.set_start(s)
            if len(flagged): net.n[flagged] = float(tau0)
            if agent.get('prio') in ('cs', 'csocc'):
                # change probability carried forward in time: a cell felt with c at step t has changed since with
                # 1 - (1 - c)(1 - h)^(now - t), h = the belief's running change rate; never-felt cells start at c = 0, t = 0
                cfw = 1.0 - (1.0 - ccell) * (1.0 - bel.h) ** (steps - tfelt)
                cst = cfw[tab.cx[mid_n], tab.cy[mid_n]].max(-1)
            else:
                cst = ccell[tab.cx[mid_n], tab.cy[mid_n]].max(-1)   # per state: largest change probability over its after-action cells
            for _ in range(D):
                pr_ = agent.get('prio')
                if agent['B'] >= 1.0: mask = None; u = None
                else:
                    if pr_ is None: w = np.zeros(NS)
                    elif pr_ in ('c', 'cs'): w = cst.copy()
                    elif pr_ == 'csocc': w = cst * net.occ
                    elif pr_ == 'cocc': w = cst * net.occ
                    elif pr_ == 'rocc': w = net.resid() * net.occ
                    elif pr_ == 'crocc': w = cst * net.resid() * net.occ
                    else: raise ValueError(pr_)
                    prio_evals += int(pr_ is not None)
                    u = rates(w, agent['B'], agent['u_min'], ng); mask = rngm.random(NS) < u; mask[g] = True
                net.step_mask(mask)
                k = int(ng.sum()) if mask is None else int((mask & ng).sum()); upd += k; ticks += 1
                if steps >= t_change: upd_post += k
                if changed_states is not None and changed_states.any():
                    mk = np.ones(NS, bool) if mask is None else mask
                    upd_changed += mk[changed_states].mean(); upd_other += mk[ng & ~changed_states].mean(); n_changed_ticks += 1
            pol = net.policy()
        elif agent['type'] == 'ps':
            ps.set_table(idx_b, pr_b, rows_changed); b = ps.run(int(round(agent['B'] * ng.sum() * D)))
            backups += b; ps_ops += ps.ops; pol = ps.policy()
        elif agent['type'] == 'vi_model':
            pol = model_q(idx_b, pr_b).argmax(-1)
        else:
            pol = true_tabq()[2].argmax(-1)
        a = int(pol[s])
        it_, pt_, qt = true_tabq()
        psucc.append(exact_success(pol, it_, pt_, g, s, H - steps))
        if steps >= t_change: loss.append(float(qt[s].max() - qt[s, a]))
        landed, mid = world.land(pos, a, rngw)
        c = bel.feel(mid, landed); ccell[mid] = c; tfelt[mid] = steps + 1
        if c > 0.5: pending.add(int(room.sid[mid]))
        pos = landed; steps += 1
    return dict(reached=reached, steps=steps, H=H, t_change=t_change, loss_post=float(np.mean(loss)) if loss else None,
                n_post=len(loss), psucc0=psucc[0] if psucc else None, psucc_change=psucc[t_change] if len(psucc) > t_change else None,
                updates=int(upd), updates_post=int(upd_post), updates_K=int(upd * cfg['K']), ticks=int(ticks),
                backups=int(backups), ps_ops=int(ps_ops), prio_evals=int(prio_evals),
                rate_changed=upd_changed / n_changed_ticks if n_changed_ticks else None,
                rate_other=upd_other / n_changed_ticks if n_changed_ticks else None, change=ch)


# ---------------- problems and agents ----------------
KINDS = ['gust_detour', 'block', 'mild', 'none']

def pick_problems(room, cfg, tab, nq, rng, max_tries=400):
    """Per kind, the first nq random problems (start, goal) that meet the kind's rule on the value of knowing (PLAN_S18 4):
    gust_detour / block: gain >= 0.05; mild: |gain| < 0.01; none: any. Long courses as in follow-up 5 (L >= one side)."""
    out = {k: [] for k in KINDS}; tries = 0
    while tries < max_tries and any(len(v) < nq for v in out.values()):
        tries += 1
        s0 = int(rng.integers(room.NS)); g = goal_set(room, room.cells[rng.integers(room.NS)])
        if g[s0]: continue
        L = bfs(room, s0, g)
        if L is None or L < max(cfg['min_L'], cfg['min_L_mult'] * room.n): continue
        for kind in KINDS:
            if len(out[kind]) >= nq: continue
            if kind == 'none': out[kind].append((s0, g, int(L), None)); continue
            gain, ch = course_gain(room, cfg, tab, g, s0, L, kind)
            if gain is None: continue
            if (kind == 'mild' and abs(gain) < 0.01) or (kind != 'mild' and gain >= 0.05):
                out[kind].append((s0, g, int(L), float(gain)))
    return out, tries


def agents(cfg, size):
    out = [dict(name='P0', type='net', prio=None, B=1.0, u_min=0.0)]
    for B in cfg['budgets']:
        tag = f'B{B:g}'
        out.append(dict(name=f'U_{tag}', type='net', prio=None, B=B, u_min=0.0))
        for p in (cfg['prios'] if cfg.get('prios') else ['c', 'cocc', 'rocc', 'crocc'] if size in cfg['explore_sizes'] else ['cocc', 'rocc']):
            out.append(dict(name=f'{p}_{tag}_f', type='net', prio=p, B=B, u_min=B / 2))
            if size in cfg['floor0_sizes']: out.append(dict(name=f'{p}_{tag}_f0', type='net', prio=p, B=B, u_min=0.0))
        out.append(dict(name=f'PS_{tag}', type='ps', B=B))
    out += [dict(name='vi_model', type='vi_model'), dict(name='vi_true', type='vi_true')]
    return out


CFG = dict(s16.CFG); CFG.update(track=True, split_rng=False, budgets=[0.125, 0.25, 0.5], D_mult=8, nq=2,
                               explore_sizes=[16], floor0_sizes=[16])

def setup(size, extra=None):
    cfg = dict(CFG); cfg.update(s11.SIZE[size])
    if extra: cfg.update(extra)
    cfg['gamma'] = 1 - 1 / (2 * cfg['n']); cfg['K'] = int(cfg['n'] * cfg['Kper']); cfg['D'] = int(cfg['D_mult'] * cfg['n'])
    net_nn = s9.train_nn(cfg, np.random.default_rng(0))
    Lv = len(cfg['levels']); P_model = softmax(net_nn.logits(np.eye(Lv))); P_model[P_model < cfg['p_floor']] = 0; P_model /= P_model.sum(-1, keepdims=True)
    return cfg, P_model


def run_map(size, r, out, cfg, P_model, agent_filter=None, kinds=None):
    room = WindRoom(r, cfg)
    P_true = np.stack([room.drift_prob(sg) for sg in cfg['levels']])
    width = int(max((P_model > 0).sum(-1).max(), (P_true > 1e-15).sum(-1).max())); tab = Tables(room, width)
    probs, tries = pick_problems(room, cfg, tab, cfg['nq'], np.random.default_rng([r, 18]))
    d = os.path.join(out, f'n{size}_r{r}'); os.makedirs(d, exist_ok=True)
    json.dump({k: [(p[0], int(p[1].sum()), p[2], p[3]) for p in v] for k, v in probs.items()} | dict(tries=tries), open(os.path.join(d, 'problems.json'), 'w'))
    AG = agents(cfg, size)
    if agent_filter: AG = [a for a in AG if agent_filter(a['name'])]
    for kind in (kinds or KINDS):
        for qi, (s0, g, L, gain) in enumerate(probs[kind]):
            warm = None
            for ag in AG:
                pf = os.path.join(d, kind, f'q{qi}_{ag["name"]}.json')
                if os.path.exists(pf): continue
                if ag['type'] == 'net' and warm is None:
                    idx0, pr0 = tab.build(room.obs, Belief(room, cfg, P_model).Pcell()); t0 = time.time()
                    warm = warmup(idx0, pr0, g, cfg, [size, r, qi, KINDS.index(kind), 3], s0)
                t0 = time.time()
                seeds = dict(world=[size, r, qi, KINDS.index(kind), 1], mask=[size, r, qi, KINDS.index(kind), 4])
                e = episode(room, g, s0, L, kind, ag, cfg, P_model, tab, seeds, warm)
                e.update(sec=time.time() - t0, L=L, gain=gain, agent=ag['name'], warm_ticks=warm[2]['ticks'] if warm else 0)
                os.makedirs(os.path.dirname(pf), exist_ok=True); tmp = f'{pf}.{os.getpid()}.tmp'; json.dump(e, open(tmp, 'w')); os.replace(tmp, pf)
                print(json.dumps(dict(n=size, r=r, kind=kind, q=qi, ag=ag['name'], ok=e['reached'], lp=None if e['loss_post'] is None else round(e['loss_post'], 5),
                                      upd=e['updates'], bk=e['backups'], sec=round(e['sec'], 1))), flush=True)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--size', type=int, default=16); ap.add_argument('--maps', default='1')
    ap.add_argument('--out', default='/tmp/s18'); ap.add_argument('--set', default=''); ap.add_argument('--agents', default='')
    ap.add_argument('--kinds', default='')
    a = ap.parse_args()
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
    cfg, P_model = setup(a.size, json.loads(a.set) if a.set else None)
    flt = (lambda nm: any(nm.startswith(p) for p in a.agents.split(','))) if a.agents else None
    for r in [int(x) for x in a.maps.split(',')]: run_map(a.size, r, a.out, cfg, P_model, flt, a.kinds.split(',') if a.kinds else None)
