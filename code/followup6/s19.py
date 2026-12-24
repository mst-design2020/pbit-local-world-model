# s19 (2026-12-18): how long to think and where to think, both from the network's own time averages (plans/PLAN_S19_ja.md).
# S17 : follow-up 5 stopping rule on the remaining movement of each state's averages (delta), action read from the values,
#       bank of unused ticks for flag steps; every state updated on every tick.
# A1  : the same stopping rule and bank; on each tick a state is updated with probability
#       u_s = 1 if it is still moving (r_s > delta*m_s) or the 'still changing' wave reached it within tau0 ticks,
#       u_s = min(1, r_s / (delta*m_s)) * min(1, occ_s / (occ_frac * max occ)) otherwise.
#       No budget and no floor: both factors are ratios of the network's own quantities to its own stopping threshold.
# A2  : A1, and the binary reset of the averaging length on a change flag (c > 1/2) is replaced by a continuous one,
#       n <- tau0 + (n - tau0)(1 - q_s), q_s = change probability since the last step of the state's after-action cells
#       (c where the cell was felt, else the belief's running change rate h). Wave origins: states with q_s > h.
# F_D : fixed D ticks per step, every state (loss-compute reference).   PS : prioritized sweeping to a relative residual delta.
import sys, os, json, time, copy, heapq, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s18
from s18 import MaskNet, PSweep, plan_course, apply_course, pick_problems, KINDS, setup
import s16
from s16 import Tables, World, Belief, warmup
import s20rule; think = s20rule.think
sys.path.insert(0, os.path.join(HERE, '../followup7'))
import ops23, planners23, s24
from s9 import WindRoom
from s10 import vi_disc
from s12 import exact_success


class AdaptNet(MaskNet):
    """MaskNet whose step() (called by s16.think) draws the tick's mask from the rule of A1. _mode None = every state."""
    _mode = None

    def step(self):
        ng = ~self.g
        if self._mode is None:
            mask = None; k = int(ng.sum())
        else:
            if not hasattr(self, 'Wm'): self.track_reset()
            if self._mode == 'uni':   # U_match: the same rate for every state (A1's realised mean rate on the same problem)
                u = np.full(self.NS, self._rate)
            else:
                st = self._st; th = self._delta * self.m
                ratio = self.resid() / np.maximum(th, 1e-12)
                occ_max = max(self.occ.max(), 1e-12); rel = np.minimum(1.0, self.occ / (self.cfg['occ_frac'] * occ_max))
                look = rel >= 1.0
                waved = (st['T'] - st['arrive']) < self.cfg['tau0']
                fr = np.minimum(1.0, ratio) if self._use_r else 1.0
                fo = rel if self._use_occ else 1.0
                u = np.where(look & ((ratio >= 1.0) | waved), 1.0, fr * fo)
                # v2 (review): a state's own time scale is a floor, so a state that is not updated still gets looked at
                # about once per averaging length n_s (no fixed number; n_s is the network's own averaging length)
                u = np.maximum(u, 1.0 / np.maximum(self.n, 1.0))
            mask = self._rng.random(self.NS) < u; mask[self.g] = True; k = int((mask & ng).sum())
        self._upd += k
        if self._chg is not None and self._chg.any():
            mk = np.ones(self.NS, bool) if mask is None else mask
            self._rc[0] += mk[self._chg].mean(); self._rc[1] += mk[ng & ~self._chg].mean(); self._rc[2] += 1
        _t = time.process_time(); self.step_mask(mask); self._tstep = getattr(self, '_tstep', 0.0) + time.process_time() - _t   # v2: CPU of the p-bit sampling itself


class RAdaptNet(s24.RNet, AdaptNet):
    """s24: AdaptNet with the ratio-only parts (s24.RNet.step_mask replaces the tick)."""


class PSRel(PSweep):
    """Prioritized sweeping whose priority is the residual relative to the state's value; runs until the top is below delta."""
    def _push(self, s, p):
        r = p / max(self.v[s], 1e-6)
        if r > 1e-12: heapq.heappush(self.heap, (-r, s)); self.ops += 1

    def run_rel(self, delta, cap):
        used = 0
        while self.heap and used < cap:
            negr, s = self.heap[0]
            if -negr < delta: break
            heapq.heappop(self.heap); self.ops += 1
            if self.g[s]: continue
            nv = self._q(s).max(); dv = abs(nv - self.v[s]); self.v[s] = nv; used += 1
            if dv > 1e-12:
                for sp, p in self.pred[s]: self._push(sp, self.gamma * p * dv)
        return used


def agents(cfg):
    n = cfg['n']; out = []
    for d in cfg['deltas']:
        t = f'd{d:g}'
        out.append(dict(name=f'S17_{t}', type='net', mode=None, delta=d))
        out.append(dict(name=f'A1_{t}', type='net', mode='a1', delta=d))
        out.append(dict(name=f'Um_{t}', type='net', mode='uni', delta=d, match=f'A1_{t}'))
        out.append(dict(name=f'PS_{t}', type='ps', delta=d))
    d = cfg['deltas'][1]; t = f'd{d:g}'   # decompositions and A2F (exploratory) at the middle delta
    out.append(dict(name=f'A1r_{t}', type='net', mode='a1', delta=d, use_occ=False))
    out.append(dict(name=f'A1o_{t}', type='net', mode='a1', delta=d, use_r=False))
    out.append(dict(name=f'A2F_{t}', type='net', mode='a1', delta=d, cont=True))
    for k in cfg['fixed_mult']:
        out.append(dict(name=f'F_{k}n', type='fixed', D=k * n, delta=cfg['deltas'][0]))
    for d in cfg['deltas']:   # s20 (exploratory): stop on the discounted downstream remaining movement
        out.append(dict(name=f'E_d{d:g}', type='net', mode=None, delta=d, stop='err', wave=False))
        out.append(dict(name=f'Ew_d{d:g}', type='net', mode=None, delta=d, stop='err', wave=True))
        out.append(dict(name=f'Em_d{d:g}', type='net', mode=None, delta=d, stop='err', wave=False, emove=True))
    out.append(dict(name='Eg', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, emove=True, gapstop=True))
    out.append(dict(name='Ea', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True))
    out.append(dict(name='Ev', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True))
    out.append(dict(name='EL', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, need_stop=True))
    out.append(dict(name='ELv', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, need_stop=True, emp_var=True))
    out.append(dict(name='ELb', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, need_stop=True, bread=True))
    out.append(dict(name='ELg', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, need_stop=True, bread=True, greedy=True, dconv=True))
    out.append(dict(name='ELe', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, bread=True, ei_stop=True))
    out.append(dict(name='ELbd', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, need_stop=True, bread=True, dread=True))
    out.append(dict(name='ELed', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, bread=True, ei_stop=True, dread=True))
    out.append(dict(name='ELp', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, bread=True, ei_stop=True, dread=True, ei_path=True))
    out.append(dict(name='ELp0', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, bread=True, ei_stop=True, dread=True, ei_path=True, nodelta=True))
    out.append(dict(name='ELpm', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, bread=True, ei_stop=True, ei_path=True))
    # s21 (12-19): the simplest form -- expected-loss stop, window tau0, nothing propagated, action read from m
    out.append(dict(name='ELs', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, bread=True, ei_stop=True, nodelta=True))
    # s23 (12-24): E1 = the same discount gamma in Q2 as in VQ and the exact model; E2-b = variance of the difference of the two
    # actions with their shared successors cancelling (diagonal approximation). ELed2 = ELed + E1 + E2-b.
    out.append(dict(name='ELedg', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, bread=True, ei_stop=True, dread=True, gfix=True))
    out.append(dict(name='ELed2', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, bread=True, ei_stop=True, dread=True, gfix=True, dvar='diag'))
    out.append(dict(name='ELc', type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, need_stop=True, bread=True, dconv=True))
    # s23 (12-24): standard planners on the same learned table, several values of their own stopping parameter (a curve)
    for d in (0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003, 1e-6):   # 1e-6: the near-exact end, also the implementation check
        for algo, nm in (('vij', 'VIj'), ('vigs', 'VIgs'), ('psm', 'PSm'), ('lrtdp_all', 'LRa'), ('lrtdp_reach', 'LRr')):
            out.append(dict(name=f'{nm}_{d:g}', type='plan', algo=algo, param=d))
    for t in (1, 2, 4, 8, 16, 32, 64, 256):
        out.append(dict(name=f'RTDP_{t}', type='plan', algo='rtdp', param=t))
    # s24 (12-24): ratio-only parts on top of ELed2, one at a time, and all of them (plans sims/e22/s24/PLAN_S24.md)
    e2 = dict(type='net', mode=None, delta=cfg['deltas'][1], stop='err', wave=False, signed=True, signed_var=True, bread=True, ei_stop=True, dread=True, gfix=True, dvar='diag')
    out.append(dict(e2, name='Ra', ract=True))
    out.append(dict(e2, name='Ram', ract=True, rint=True))
    out.append(dict(e2, name='Ramc', ract=True, rint=True, rchg=True))
    out.append(dict(e2, name='Rs', rstop=True, rread=True, track=False))
    out.append(dict(e2, name='Rall', ract=True, rint=True, rchg=True, rstop=True, rread=True, track=False))
    out.append(dict(e2, name='Rall2', ract=True, rint=True, rchg=True, rstop=True, rread=True, track=False, rdbl=True, rtie=True, rsel=True))
    out.append(dict(e2, name='Rad', ract=True, rdbl=True))
    for d in (0.05, 0.0125, 0.003):
        out.append(dict(name=f'VIjq_{d:g}', type='plan', algo='vij', param=d, qbits=16))
        out.append(dict(name=f'PSmq_{d:g}', type='plan', algo='psm', param=d, qbits=16))
    for N in (8, 32, 128):
        out.append(dict(name=f'MC_{N}', type='plan', algo='mc', param=N))
    return out + [dict(name='vi_model', type='vi_model'), dict(name='vi_true', type='vi_true')]


def probe_settled(net, V, fs, ok, look, delta, ks, step, t_change):
    """s20 diagnosis (read only): copy the network and keep updating every state with no stopping rule. For the states the
    rule called settled while |m - V_model| > delta V (fs), record after +k ticks how many are still wrong, how far m moved,
    and how far it still is from V. Moves toward V = slow movement the rule missed; stays put away from V = a fixed point
    of the sampled backup that differs from V_model (bias), which no movement-based rule can see."""
    c = copy.deepcopy(net); c._mode = None
    m0 = c.m.copy(); out = dict(step=int(step), post=bool(step >= t_change), n_fs=int(fs.sum()), n_ok=int(ok.sum()), n_look=int(look.sum()),
                              err0=float((np.abs(m0 - V) / np.maximum(V, 1e-12))[fs].mean()) if fs.any() else None, k={})
    done = 0; prev = m0.copy()
    for k in sorted(ks):
        for _ in range(k - done): c.step()
        done = k; mk = c.m.copy(); rel = np.abs(mk - V) / np.maximum(V, 1e-12)
        out['k'][int(k)] = dict(still_wrong=float((rel[fs] > delta).mean()) if fs.any() else None,
                                err=float(rel[fs].mean()) if fs.any() else None,
                                moved=float((np.abs(mk - m0) / np.maximum(m0, 1e-12))[fs].mean()) if fs.any() else None,
                                toward=float(((np.abs(mk - V) < np.abs(m0 - V)))[fs].mean()) if fs.any() else None,
                                drift_last=float((np.abs(mk - prev) / np.maximum(mk, 1e-12))[fs].mean()) if fs.any() else None,
                                ok_wrong=float((rel[ok] > delta).mean()) if ok.any() else None,
                                look_wrong=float((rel[look] > delta).mean()) if look.any() else None)
        prev = mk
    return out


def episode(room, g, s0, L, kind, agent, cfg, P_model, tab, seeds, warm):
    rngw = np.random.default_rng(seeds['world']); world = World(room, cfg); bel = Belief(room, cfg, P_model)
    gamma = cfg['gamma']; NS = room.NS; ng = ~g; tau0 = cfg['tau0']; n = cfg['n']
    g_cells = set(room.cells[k] for k in np.nonzero(g)[0])
    pos = room.cells[s0]; ch = plan_course(kind, world, pos, g_cells, L, cfg); t_change = ch['step']
    H = int(np.ceil(1.5 * ch['Lp'])) + 2; Dcap = cfg['D_mult'] * n
    idx_b, pr_b = tab.build(bel.obs, bel.Pcell()); cells_xy = tuple(np.array(room.cells).T)
    acfg = dict(cfg); acfg.update(stop=agent.get('stop', 'resid'), read='q', delta=agent.get('delta', cfg['deltas'][0]), wave=agent.get('wave', True), emove=agent.get('emove', False), gapstop=agent.get('gapstop', False), signed=agent.get('signed', False), signed_var=agent.get('signed_var', False), need_stop=agent.get('need_stop', False), emp_var=agent.get('emp_var', False), bread=agent.get('bread', False), greedy=agent.get('greedy', False), dconv=agent.get('dconv', False), ei_stop=agent.get('ei_stop', False), dread=agent.get('dread', False), ei_path=agent.get('ei_path', False), nodelta=agent.get('nodelta', False), gfix=agent.get('gfix', False), dvar=agent.get('dvar'),
                ract=agent.get('ract', False), rint=agent.get('rint', False), rchg=agent.get('rchg', False), rstop=agent.get('rstop', False), rread=agent.get('rread', False), rdbl=agent.get('rdbl', False), rtie=agent.get('rtie', False), rsel=agent.get('rsel', False))
    if 'track' in agent: acfg['track'] = agent['track']
    RF = any(acfg[k] for k in ('ract', 'rint', 'rchg', 'rstop'))
    net = st = ps = None
    if agent['type'] in ('net', 'fixed'):
        net, st, _ = copy.deepcopy(warm[agent['delta']]); net.__class__ = RAdaptNet if RF else AdaptNet; net.cfg = acfg
        net._mode = agent.get('mode'); net._st = st; net._delta = acfg['delta']; net._upd = 0; net._tstep = 0.0
        net._rng = np.random.default_rng(seeds['mask']); net._chg = None
        if 'net' in seeds: net.rng = np.random.default_rng(seeds['net'])   # s20 v2 repeats: fresh sampling noise after the shared warm-up
        net._rc = [0.0, 0.0, 0]
        net._use_r = agent.get('use_r', True); net._use_occ = agent.get('use_occ', True); net._rate = agent.get('rate', 1.0)
    if agent['type'] == 'ps': ps = PSRel(idx_b, pr_b, g, gamma, vi_disc(idx_b, pr_b, g, gamma)[0])
    pl = None; ops_all = ops23.new(); ops_post = ops23.new(); Wc = ops23.W1 if agent.get('W', 1) == 1 else ops23.W2
    if agent['type'] == 'plan':   # s23 standard planners, warm-started from the converged values of the first table (as PS)
        v0 = vi_disc(idx_b, pr_b, g, gamma)[0]; prng = np.random.default_rng(seeds['mask'])
        k = agent['algo']
        if k in ('vij', 'vigs'): pl = planners23.VI(idx_b, pr_b, g, gamma, v0, gs=(k == 'vigs'))
        elif k == 'psm': pl = planners23.PS(idx_b, pr_b, g, gamma, v0)
        elif k in ('lrtdp_all', 'lrtdp_reach'): pl = planners23.LRTDP(idx_b, pr_b, g, gamma, v0, unlabel=k.split('_')[1], depth=H, rng=prng)
        elif k == 'rtdp': pl = planners23.RTDP(idx_b, pr_b, g, gamma, v0, depth=H, rng=prng)
        elif k == 'mc': pl = planners23.MC(idx_b, pr_b, g, gamma, v0, depth=H, rng=prng)
        if agent.get('qbits'): pl.qbits = agent['qbits']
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
    steps = 0; reached = False; loss = []; psucc = []; ticks = 0; ticks_post = 0; upd_post = 0; backups = 0; bank = 0
    pending = set(); new_rock = False; felt = {}; deadline = 0; flags = 0; diag_err = []; diag_dv = []; agree = []; fs_num = 0; fs_den = 0; psops = 0; probes = []; seq = []; used = 0; cpu_think = 0.0
    while True:
        s = room.sid[pos]
        if g[s]: reached = True; break
        if steps >= H: break
        if steps == t_change:
            apply_course(ch, world, pos)
            if net is not None and ch['applied'] and ch['cells']:
                cc = np.zeros((room.n, room.n), bool)
                for x in ch['cells']: cc[tuple(x)] = True
                net._chg = cc[tab.cx[tab.mid], tab.cy[tab.mid]].any(-1) & ng
        new_rock = bel.see(world, pos) or new_rock
        idx_n, pr_n = tab.build(bel.obs, bel.Pcell()); mid_n = tab.mid
        rock_rows = (idx_n != idx_b).any((1, 2)) & ng if new_rock else np.zeros(NS, bool)
        rows_changed = np.nonzero(((idx_n != idx_b).any((1, 2)) | (np.abs(pr_n - pr_b) > 1e-12).any((1, 2))) & ng)[0]
        idx_b, pr_b = idx_n, pr_n
        if agent['type'] in ('net', 'fixed'):
            net.set_table(idx_b, pr_b); net.set_start(s); u0 = net._upd
            if agent.get('cont'):   # A2F (v2): forget by the observed change probability only; unobserved cells are not forgotten
                qcell = np.zeros((room.n, room.n))
                for cell, c in felt.items(): qcell[cell] = c
                q = qcell[tab.cx[mid_n], tab.cy[mid_n]].max(-1); q[g] = 0.0
                net.n = tau0 + (net.n - tau0) * (1.0 - q)
                org = np.zeros(NS, bool)
                if pending:
                    pc = np.zeros(NS, bool); pc[list(pending)] = True; org = pc[mid_n].any(-1) & ng   # wave origins: as the S17 flag
                org = np.nonzero(org)[0]
                st['origin'][org] = st['T'] + 1; st['arrive'][org] = st['T'] + 1
                flagged = np.nonzero(rock_rows)[0]; is_flag = len(org) > 0 or len(flagged) > 0
            else:
                fl = rock_rows.copy()
                if pending:
                    pc = np.zeros(NS, bool); pc[list(pending)] = True; fl |= pc[mid_n].any(-1) & ng
                flagged = np.nonzero(fl)[0]; is_flag = len(flagged) > 0
            flags += int(is_flag)
            if agent['type'] == 'net':
                D_eff = Dcap + (bank if is_flag else 0)
                net._dbg = None; net._dbg_pairs = None; _t = time.process_time(); info = (s24.think_r if acfg['rstop'] else think)(net, st, acfg, D_eff, 1, 1, flagged); cpu_think += time.process_time() - _t; used = info['ticks']; deadline += int(info['deadline'])
                bank = max(bank + Dcap - used, 0)
            else:
                if len(flagged): net.n[flagged] = float(tau0)
                for _ in range(agent['D']): net.step(); st['T'] += 1
                used = agent['D']
            ticks += used
            if used:   # s23: operation counts of the ticks this step (network tick + stopping rule), from the table's sizes
                nz = ops23.Nnz(pr_b); one = ops23.new()
                if RF: s24.r_tick(one, net, nz, cfg['K'])
                else: ops23.pbit_tick(one, net, nz, np.arange(NS), cfg['K'])
                if agent['type'] == 'net' and acfg['rstop']: s24.r_stop(one, NS, pr_b.shape[1], acfg['rtie'])
                elif agent['type'] == 'net' and acfg.get('ei_stop'): ops23.eled_stop(one, nz, NS, pr_b.shape[1], acfg.get('dvar') == 'diag')
                elif agent['type'] == 'net': ops23.s17_stop(one, nz, NS, pr_b.shape[1])
                for kk in one:
                    ops_all[kk] += used * one[kk]
                    if steps >= t_change: ops_post[kk] += used * one[kk]
            if steps >= t_change: ticks_post += used; upd_post += net._upd - u0
            pol = net.cnt.argmax(-1) if acfg['rread'] else (net._polD if (acfg.get('dread') and getattr(net, '_polD', None) is not None) else net.qread())
        elif agent['type'] == 'plan':
            b0 = pl.backups; c0 = dict(pl.ops)   # 12-24 fix: the planner's own work on a table change counts too
            pl.set_table(idx_b, pr_b, rows_changed); pl.s0 = s
            nz = ops23.Nnz(pr_b); one = ops23.new(); ops23.pbit_tick(one, type('o', (), dict(walk=np.full(cfg['K'], s), cfg=acfg))(), nz, np.arange(NS), cfg['K'])
            ops23.eled_stop(one, nz, NS, pr_b.shape[1], True); cap = Dcap * ops23.total(one, Wc)   # per-step cap: 8n ticks of ELed2
            _t = time.process_time(); r_ = pl.run(agent['param'], cap, Wc); cpu_think += time.process_time() - _t
            deadline += int(ops23.total(pl.ops, Wc) - ops23.total(c0, Wc) >= cap)
            if agent.get('qbits'): pl.ops['imul'] = pl.ops['mul']; pl.ops['iadd'] = pl.ops['add']   # s24: fixed-point values, integer arithmetic
            for kk in pl.ops:
                dlt = pl.ops[kk] - c0[kk]; ops_all[kk] += dlt
                if steps >= t_change: ops_post[kk] += dlt
            backups += pl.backups - b0; used = r_
            if steps >= t_change: upd_post += pl.backups - b0
            pol = pl.policy()
        elif agent['type'] == 'ps':
            ps.set_table(idx_b, pr_b, rows_changed); b = ps.run_rel(agent['delta'], int(Dcap * ng.sum()))
            backups += b; psops += ps.ops; pol = ps.policy()
            if steps >= t_change: upd_post += b
        elif agent['type'] == 'vi_model':
            pol = model_q(idx_b, pr_b).argmax(-1)
        else:
            pol = true_tabq()[2].argmax(-1)
        pending = set(); new_rock = False; felt = {}
        a = int(pol[s]); it_, pt_, qt = true_tabq()
        if net is not None or agent['type'] in ('ps', 'plan'):   # v2 (review): measures beside the on-trajectory regret
            qm = model_q(idx_b, pr_b); need = s16.need_of(qm, idx_b, pr_b, g, s, H - steps); ar = np.arange(NS)
            gap = qm.max(-1) - qm[ar, pol]; gap[g] = 0.0; diag_err.append(float((need * gap).sum()))   # need-weighted model regret
            agree.append(int(pol[s] == qm[s].argmax()))
            if net is not None:
                V = qm.max(-1) * ng + g; dv = np.abs(net.m - V)
                diag_dv.append(float((need * dv).sum() / max(need.sum(), 1e-12)))
                th = acfg['delta'] * net.m; look = ng & (net.occ >= cfg['occ_frac'] * max(net.occ.max(), 1e-12))
                settled = ((st['etot'] if acfg.get('stop') == 'err' and 'etot' in st else net.resid()) <= th) & look; wrong = dv > acfg['delta'] * V
                fs_num += int((settled & wrong).sum()); fs_den += int(wrong[look].sum())
                if cfg.get('probe') and agent['type'] == 'net' and (steps == 0 or steps == t_change or (steps > t_change and is_flag)):
                    probes.append(probe_settled(net, V, settled & wrong, settled & ~wrong, look, acfg['delta'], cfg['probe'], steps, t_change))
        if steps >= t_change: loss.append(float(qt[s].max() - qt[s, a]))
        seq.append(dict(step=steps, s=int(s), a=a, best=int(qt[s].argmax()), reg=float(qt[s].max() - qt[s, a]), mbest=int(qm[s].argmax()) if (net is not None or agent['type'] in ('ps', 'plan')) else None, mreg=float(qm[s].max() - qm[s, a]) if (net is not None or agent['type'] in ('ps', 'plan')) else None, derr=diag_err[-1] if diag_err and (net is not None or agent['type'] in ('ps', 'plan')) else None, ticks=int(used) if net is not None and agent['type'] == 'net' else None,
                        **(dict(net._dbg, mgap=float(qm[s, net._dbg['c2']] - qm[s, net._dbg['ref']])) if net is not None and getattr(net, '_dbg', None) else {}),
                        **(dict(pairs=net._dbg_pairs, qm=qm[s].tolist()) if cfg.get('pairs') and net is not None and getattr(net, '_dbg_pairs', None) else {})))
        landed, mid = world.land(pos, a, rngw)
        c = bel.feel(mid, landed); felt[tuple(mid)] = max(c, felt.get(tuple(mid), 0.0))
        if c > 0.5: pending.add(int(room.sid[mid]))
        pos = landed; steps += 1
    rc = net._rc if net is not None else [0, 0, 0]
    return dict(reached=reached, steps=steps, H=H, t_change=t_change, loss_post=float(np.mean(loss)) if loss else None,
                n_post=len(loss), psucc0=psucc[0] if psucc else None, ticks=int(ticks), ticks_post=int(ticks_post),
                updates=int(net._upd) if net is not None else int(backups), updates_post=int(upd_post), backups=int(backups),
                deadline=deadline, flags=flags, rate_changed=rc[0] / rc[2] if rc[2] else None, rate_other=rc[1] / rc[2] if rc[2] else None,
                diag_err=float(np.mean(diag_err)) if diag_err else None, diag_dv=float(np.mean(diag_dv)) if diag_dv else None,
                agree=float(np.mean(agree)) if agree else None, false_settled=fs_num / fs_den if fs_den else None, ps_ops=int(psops), change=ch, probes=probes, seq=seq,
                cpu_think=cpu_think, ops_all=ops_all, ops_post=ops_post, cpu_step=float(getattr(net, '_tstep', 0.0)) if net is not None else 0.0)


CFG = dict(s18.CFG); CFG.update(deltas=[0.05, 0.025, 0.0125], fixed_mult=[1, 2, 4, 8], nq_main=4, nq_side=2, max_warm=4096)


def run_map(size, r, out, cfg, P_model, agent_filter=None, kinds=None):
    room = WindRoom(r, cfg)
    P_true = np.stack([room.drift_prob(sg) for sg in cfg['levels']])
    width = int(max((P_model > 0).sum(-1).max(), (P_true > 1e-15).sum(-1).max())); tab = Tables(room, width)
    probs, tries = pick_problems(room, cfg, tab, cfg['nq_main'], np.random.default_rng([r, 19]))
    d = os.path.join(out, f'n{size}_r{r}'); os.makedirs(d, exist_ok=True)
    json.dump({k: [(p[0], int(p[1].sum()), p[2], p[3]) for p in v] for k, v in probs.items()} | dict(tries=tries), open(os.path.join(d, 'problems.json'), 'w'))
    AG = agents(cfg)
    if agent_filter: AG = [a for a in AG if agent_filter(a['name'])]
    for kind in (kinds or KINDS):
        nq = cfg['nq_main'] if kind == 'block' else cfg['nq_side']
        for qi, (s0, g, L, gain) in enumerate(probs[kind][:nq]):
          warm = None; wt = {}
          for rep in range(cfg.get('s20_reps', 1) if kind == 'block' else cfg.get('s20_reps_side', 1)):   # s20 v2: repeated runs of the same problem (rep 0 = the s19 seeds and file names)
            for ag in AG:
                pf = os.path.join(d, kind, f'q{qi}_{ag["name"]}.json' if rep == 0 else f'q{qi}_{ag["name"]}_r{rep}.json')
                if os.path.exists(pf): continue
                if ag['type'] in ('net', 'fixed') and warm is None:
                    idx0, pr0 = tab.build(room.obs, Belief(room, cfg, P_model).Pcell()); warm = {}
                    for dl in [x for x in cfg['deltas'] if any(a.get('delta') == x for a in AG if a['type'] in ('net', 'fixed'))]:   # only the warm-ups some agent uses
                        wc = dict(cfg); wc.update(stop='resid', read='q', delta=dl)
                        warm[dl] = warmup(idx0, pr0, g, wc, [size, r, qi, KINDS.index(kind), 3], s0); wt[dl] = warm[dl][2]['ticks']
                if ag.get('match'):   # U_match: A1's realised mean update rate on this problem
                    ea = json.load(open(os.path.join(d, kind, f'q{qi}_{ag["match"]}.json')))
                    ag = dict(ag, rate=ea['updates'] / max(ea['ticks'] * int((~g).sum()), 1))
                t0 = time.time()
                seeds = dict(world=[size, r, qi, KINDS.index(kind), 1], mask=[size, r, qi, KINDS.index(kind), 4])
                if rep: seeds = {k: v + [rep] for k, v in seeds.items()}; seeds['net'] = [size, r, qi, KINDS.index(kind), 5, rep]
                e = episode(room, g, s0, L, kind, ag, cfg, P_model, tab, seeds, warm)
                e.update(sec=time.time() - t0, L=L, gain=gain, agent=ag['name'], warm_ticks=wt.get(ag.get('delta'), 0))
                os.makedirs(os.path.dirname(pf), exist_ok=True); tmp = f'{pf}.{os.getpid()}.tmp'; json.dump(e, open(tmp, 'w')); os.replace(tmp, pf)
                print(json.dumps(dict(n=size, r=r, kind=kind, q=qi, ag=ag['name'], lp=None if e['loss_post'] is None else round(e['loss_post'], 5),
                                      upd=e['updates_post'], tk=e['ticks_post'], sec=round(e['sec'], 1))), flush=True)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--size', type=int, default=16); ap.add_argument('--maps', default='101')
    ap.add_argument('--out', default='/tmp/s19'); ap.add_argument('--set', default=''); ap.add_argument('--agents', default='')
    ap.add_argument('--kinds', default='')
    a = ap.parse_args()
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
    cfg, P_model = setup(a.size, json.loads(a.set) if a.set else None); cfg.update({k: v for k, v in CFG.items() if k not in cfg})
    _names = {x['name'] for x in agents(cfg)}   # an exact agent name matches only itself; anything else is a prefix (s19 usage)
    flt = (lambda nm: any((nm == p) if p in _names else nm.startswith(p) for p in a.agents.split(','))) if a.agents else None
    for r in [int(x) for x in a.maps.split(',')]: run_map(a.size, r, a.out, cfg, P_model, flt, a.kinds.split(',') if a.kinds else None)
