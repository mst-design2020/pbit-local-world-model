# s12 (2026-12-09): compare stopping rules on the follow-up 3 network.
# The network is exactly the fixed form of follow-up 3 (s11.settle_adapt with mode=adapt, stop_rule=decision,
# fwd=True, consist=True, scale=True, Kper=1.0). Only the stopping rule changes.
# Each problem: run the network WITHOUT stopping up to max_ticks and record, on that single trajectory,
# the tick at which every stopping rule would have fired and the policy at that tick.
# R-hat needs independent chains: M networks with different seeds run in lockstep (cost counted x M).
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../followup3'))
import s9, s11
from s9 import WindRoom, build_tables, goal_set, bfs, NA
from s10 import vi_disc, episode_policy


class Net:
    """One copy of the follow-up 3 network (same update order as s11.settle_adapt, varK off), stepped one tick at a time."""
    def __init__(self, idx, pr, g, cfg, rng, s0):
        self.idx, self.pr, self.g, self.cfg, self.rng, self.s0 = idx, pr, g, cfg, rng, s0
        NS = len(g); K = cfg['K']; self.NS, self.K = NS, K; self.ar = np.arange(NS); tau0 = cfg['tau0']
        self.w = np.zeros((K, NS), bool); self.w[:, g] = True
        self.m = g.astype(float); self.mf = self.m.copy(); self.ms = self.m.copy(); self.n = np.full(NS, float(tau0)); self.cnt = np.zeros((NS, NA))
        self.t = 0; self.last = 0; self.pr32 = pr.astype(np.float32)   # float32 only for the speed of the sum below
        self.walk = np.full(K, s0); self.occ = np.zeros(NS); self.trips = 0; self.succ = 0
        self.cdf = np.cumsum(pr, -1); self.cdf[..., -1] = 1.0; self.dec_prev = None

    def step(self):
        c = self.cfg; idx, pr, g, rng, ar, K, NS = self.idx, self.pr, self.g, self.rng, self.ar, self.K, self.NS
        gamma = c['gamma']; tau0 = c['tau0']; m, n = self.m, self.n
        Q = (pr * m[idx]).sum(-1)
        se = np.sqrt((Q * (1 - Q) + 1.0 / (K * n[:, None])) / (K * n[:, None])).mean(-1, keepdims=True)
        se_b = se[:, 0]
        T = c['c'] * se
        z = (Q - Q.max(-1, keepdims=True)) / T; p_a = np.exp(z); p_a /= p_a.sum(-1, keepdims=True)
        u = rng.random((NS, 1)); a = np.minimum((u > p_a.cumsum(-1)).sum(-1), NA - 1)
        ii = idx[ar, a]; pp = self.pr32[ar, a]
        p = gamma * np.einsum('sj,ksj->ks', pp, self.w.astype(np.float32)[:, ii])   # same sum as s11, in float32
        self.w = rng.random((K, NS)) < p; self.w[:, g] = True
        x = self.w.mean(0); self.x = x
        m += (x - m) / n; self.mf += (x - self.mf) / tau0; m[g] = 1; self.mf[g] = 1
        self.ms += (x - self.ms) / np.maximum(n / 2, 1.0); self.ms[g] = 1   # same input, half the averaging length
        sem_f = np.sqrt((self.mf * (1 - self.mf) + 1.0 / (K * tau0)) / (K * tau0))
        zz = np.sqrt(2 * np.log(np.maximum(n, 2.0) * NS)) + c['z']
        jump = np.abs(self.mf - m) > zz * sem_f
        self.n = n = np.where(jump, float(tau0), np.minimum(n + 1, c['n_max'])); m[jump] = self.mf[jump]; self.ms[jump] = self.mf[jump]
        W = np.minimum(n, c['W'])[:, None]
        self.cnt *= (1 - 1.0 / W); self.cnt[ar, a] += 1
        self.t += 1; t = self.t
        # walkers from the start (forward estimate of success)
        walk = self.walk; aw = a[walk]; u2 = rng.random(K)
        j = np.minimum((u2[:, None] > self.cdf[walk, aw]).sum(-1), self.cdf.shape[-1] - 1)
        walk = idx[walk, aw, j]
        endt = g[walk] | (rng.random(K) > gamma)
        self.trips += int(endt.sum()); self.succ += int(g[walk].sum())
        walk = np.where(endt, self.s0, walk)
        hit = np.bincount(walk, minlength=NS) / K
        self.occ += (hit - self.occ) / min(t + 1, c['occ_tau'])
        # meaningful change of the read-out action
        dec = self.cnt.argmax(-1)
        if self.dec_prev is not None and t > 1:
            ch = (dec != self.dec_prev) & ~g
            Qn = (pr * m[idx]).sum(-1)
            gain = Qn[ar, dec] - Qn[ar, self.dec_prev]
            meaningful = ch & (np.abs(gain) > se_b) & (self.occ >= c['occ_frac'] * self.occ.max())
            if meaningful.any():
                self.last = t; self.trips = 0; self.succ = 0; walk[:] = self.s0
        self.walk = walk; self.dec_prev = dec

    def consistent(self):
        """Forward estimate (walkers) agrees with backward estimate m[s0] within noise, and the noise is <= rel * m[s0]."""
        if self.trips == 0: return False
        r = self.succ / self.trips; hw = 2 * np.sqrt(max(r * (1 - r), 1.0 / self.trips) / self.trips)
        return hw <= self.cfg['rel'] * max(self.m[self.s0], 1e-9) and abs(r - self.m[self.s0]) <= hw

    def policy(self):
        return self.cnt.argmax(-1)


def exact_success(pol, tidx, tpr, g, s0, H):
    """Probability of reaching the goal within H steps under the true world, following pol (computed from the table, no sampling)."""
    ar = np.arange(len(g)); ii = tidx[ar, pol]; pp = tpr[ar, pol]; R = g.astype(float)
    for _ in range(H):
        R = (pp * R[ii]).sum(-1); R[g] = 1.0
    return float(R[s0])


def split_rhat(x):
    """x: (chains, draws, states). Split-R-hat (Gelman et al. BDA3 / Vehtari et al. 2021, without rank normalization)."""
    C, N, S = x.shape; h = N // 2
    if h < 2: return np.full(S, np.inf)
    y = np.concatenate([x[:, :h], x[:, h:2 * h]], 0)   # 2C chains of length h
    cm = y.mean(1); B = h * cm.var(0, ddof=1); Wv = y.var(1, ddof=1).mean(0)
    var = (h - 1) / h * Wv + B / h
    r = np.sqrt(var / np.maximum(Wv, 1e-300))
    r[(Wv < 1e-14) & (B < 1e-14)] = 1.0               # constant everywhere (e.g. never reached): no disagreement
    return r


def run_problem(nidx, npr, g, s0, cfg, seed, q_vi, succ_fn):
    c = cfg; tau0 = c['tau0']; T = c['max_ticks']; M = c['M']; gamma = c['gamma']
    nets = [Net(nidx, npr, g, cfg, np.random.default_rng(list(seed) + [k]), s0) for k in range(M)]
    main = nets[0]; NS = len(g); ng = ~g
    stops = {}   # rule name -> (tick, policy)
    def fire(name, t, pol, cost_mult=1):
        if name not in stops: stops[name] = dict(t=int(t), cost=int(t * cost_mult), pol=pol.copy())
    budgets = c['budgets']; P_list = c['patience']; eps_list = c['eps']; rh_list = c['rhat']
    snaps = [[] for _ in range(M)]; agree_curve = []; snap_t = []; succ_curve = []; succ_t = []
    m_hist = []   # main chain m every tick for the value-change rule (only the last tau0 kept)
    rhat_alive = True
    for t in range(1, T + 1):
        for k, net in enumerate(nets):
            if k == 0 or rhat_alive: net.step()
        pol = main.policy(); quiet = t - main.last
        m_hist.append(main.m.copy())
        if len(m_hist) > 2 * tau0 + 1: m_hist.pop(0)
        if t in budgets: fire(f'fixed_{t}', t, pol)
        cons = main.consistent()
        if cons:
            # ours: required quiet grows with elapsed time (rho * time until last change)
            if quiet >= max(c['rho'] * main.last, 2 * tau0): fire('ours', t, pol)
            for P in P_list:
                L = P * tau0
                if quiet >= max(L, 2 * tau0): fire(f'patience_{P}', t, pol)                       # constant wait (ML "patience")
                if quiet >= max(L * L / (L + t), 2 * tau0): fire(f'collapse_{P}', t, pol)        # wait shrinks with time (urgency)
        # value-change rule (textbook value-iteration stop, applied to the running estimate over a window of tau0 ticks)
        # local settle (s13): each place compares its own running estimate m now with m tau0 ticks ago (one delay line per place);
        # settled if the change is below eps*(1-gamma)/(2*gamma) times its OWN value m(s). One shared line = "is any place unsettled".
        # (The fast-vs-slow average gap was tried first in the pilot and never settles: the fast average's own noise is above the threshold.)
        if len(m_hist) >= tau0 + 1:
            chg = np.abs(m_hist[-1] - m_hist[-1 - tau0])[ng]
            for e in c.get('local_eps', []):
                if (chg <= e * (1 - gamma) / (2 * gamma) * main.m[ng]).all(): fire(f'local_{e}', t, pol)
        # remaining-error rule (s14): two delay lines per place give the last two window changes d1, d0 of the running estimate m.
        # Part of each change is only noise. For a leaky average of length n over K replicas, the noise-only change over w ticks has
        # standard deviation sqrt(w * m(1-m) / K) / n, so its expected size is sqrt(2/pi) times that; it is subtracted (no free constant).
        # Drift ratio q = d1'/d0', remaining drift ~ q/(1-q) * d1' (a posteriori bound of a contraction, ratio estimated from the iterates).
        # The estimate's own noise is sqrt(m(1-m) / (2 K n)). Stop when, at every place, remaining drift + noise <= delta * own value,
        # delta = the accuracy we ask for (set in advance, not tuned).
        if len(m_hist) == 2 * tau0 + 1 and c.get('target', []):
            mm = main.m[ng]; nn = main.n[ng]; var1 = mm * (1 - mm) / main.K
            e_noise = np.sqrt(2 / np.pi) * np.sqrt(tau0 * var1) / nn
            d1 = np.maximum(np.abs(m_hist[-1] - m_hist[-1 - tau0])[ng] - e_noise, 0)
            d0 = np.maximum(np.abs(m_hist[-1 - tau0] - m_hist[0])[ng] - e_noise, 0)
            with np.errstate(divide='ignore', invalid='ignore'):
                qr = np.where(d1 == 0, 0.0, np.where(d0 > 0, d1 / d0, np.inf))
                rem = np.where(qr < 1, qr / (1 - qr) * d1, np.inf); rem[d1 == 0] = 0.0
            err = rem + np.sqrt(var1 / (2 * nn))
            for dl in c['target']:
                if (err <= dl * mm).all() and f'target_{dl}' not in stops:
                    fire(f'target_{dl}', t, pol); vv = q_vi.max(-1); sel = ng & (vv > 0)
                    stops[f'target_{dl}']['relerr'] = float(np.median(np.abs(main.m[sel] - vv[sel]) / vv[sel]))
                    stops[f'target_{dl}']['relerr90'] = float(np.quantile(np.abs(main.m[sel] - vv[sel]) / vv[sel], 0.9))
        # remaining-drift rule, version 2 (s14b): each place has its running estimate m (leaky average, length n) and a second leaky
        # average ms of the same input with length n/2. If the input is still drifting, the shorter average leads; the lag of m is
        # about (ms - m) * n / (n - n/2) = 2 (ms - m) (two-average trend estimate, as in double exponential smoothing). Noise-only
        # difference has sd sigma/sqrt(6n) with sigma^2 = m(1-m)/K; its expected size sqrt(2/pi)*sd is subtracted. The estimate's own
        # noise is sigma/sqrt(2n). Stop when at every place: lag + noise <= delta * own value (delta = accuracy we ask for).
        if c.get('target2', []) and t >= 2 * tau0:
            mm = main.m[ng]; nn = main.n[ng]; sig = np.sqrt(mm * (1 - mm) / main.K)
            lag = 2 * np.maximum(np.abs(main.ms[ng] - mm) - np.sqrt(2 / np.pi) * sig / np.sqrt(6 * nn), 0)
            err = lag + sig / np.sqrt(2 * nn)
            for dl in c['target2']:
                if (err <= dl * mm).all() and f'target2_{dl}' not in stops:
                    fire(f'target2_{dl}', t, pol); vv = q_vi.max(-1); sel = ng & (vv > 0); re = np.abs(main.m[sel] - vv[sel]) / vv[sel]
                    stops[f'target2_{dl}']['relerr'] = float(np.median(re)); stops[f'target2_{dl}']['relerr90'] = float(np.quantile(re, 0.9))
        if len(m_hist) >= tau0 + 1:
            dv = np.abs(m_hist[-1] - m_hist[-1 - tau0])[ng].max()
            for e in eps_list:
                if dv < e * max(main.m[s0], 1e-9) * (1 - gamma) / (2 * gamma): fire(f'value_{e}', t, pol)
        if rhat_alive and t % c['thin'] == 0:   # R-hat uses the raw draws (replica average this tick), thinned, not the running average m
            for k, net in enumerate(nets): snaps[k].append(net.x.copy())
        if t % c['eval_every'] == 0: succ_curve.append(succ_fn(pol)); succ_t.append(t)
        if t % tau0 == 0:
            ok = q_vi[np.arange(NS), pol] >= q_vi.max(-1) - 1e-3 * np.maximum(q_vi.max(-1), 1e-9) - 1e-6
            agree_curve.append(float(ok[ng].mean())); snap_t.append(t)
            if rhat_alive and len(snaps[0]) >= 8:
                h = len(snaps[0]) // 2
                x = np.stack([np.array(s[-h:]) for s in snaps])      # discard first half of the run (burn-in)
                r = split_rhat(x[:, :, ng]).max()
                for th in rh_list:
                    if r <= th: fire(f'rhat_{th}', t, pol, cost_mult=M)
                if all(f'rhat_{th}' in stops for th in rh_list): rhat_alive = False
        names_needed = ['ours'] + [f'{f}_{P}' for f in ('patience', 'collapse') for P in P_list] + [f'value_{e}' for e in eps_list] + [f'rhat_{th}' for th in rh_list] + [f'local_{e}' for e in c.get('local_eps', [])] + [f'target_{d}' for d in c.get('target', [])] + [f'target2_{d}' for d in c.get('target2', [])]
        if t >= max(budgets) and all(nm in stops for nm in names_needed): break
    t_end = t
    for nm in ['ours'] + [f'{f}_{P}' for f in ('patience', 'collapse') for P in P_list] + [f'value_{e}' for e in eps_list] + [f'local_{e}' for e in c.get('local_eps', [])] + [f'target_{d}' for d in c.get('target', [])] + [f'target2_{d}' for d in c.get('target2', [])]:
        if nm not in stops: stops[nm] = dict(t=T, cost=T, pol=main.policy().copy(), nonstop=True)
    for th in rh_list:
        if f'rhat_{th}' not in stops: stops[f'rhat_{th}'] = dict(t=T, cost=T * M, pol=main.policy().copy(), nonstop=True)
    # hindsight: first snapshot from which agreement stays >= 0.99 * its best over the run
    ac = np.array(agree_curve); best = ac.max() if len(ac) else 0
    good = ac >= 0.99 * best; first = len(ac)
    for i in range(len(ac) - 1, -1, -1):
        if not good[i]: break
        first = i
    hind = snap_t[first] if first < len(ac) else t_end
    return stops, dict(t_end=t_end, hindsight=int(hind), succ_curve=succ_curve, succ_t=succ_t)


def eval_room(seed, net, cfg, n_q, n_rep, size, room_id, qfrom=1, qto=10**9, outdir=None):
    room = WindRoom(seed, cfg); T = build_tables(room, net, cfg)
    nidx, npr, nnd = T['nn']; tidx, tpr, _ = T['true']
    rng = np.random.default_rng(seed + 7)
    out = []; nq = 0; tries = 0
    while nq < n_q and tries < 50 * n_q:
        tries += 1
        s0 = rng.integers(room.NS); gp = room.cells[rng.integers(room.NS)]; g = goal_set(room, gp)
        if g[s0]: continue
        L = bfs(room, s0, g)
        if L is None or L < cfg['min_L']: continue
        H = int(np.ceil(L * cfg['slack_mult'])) + cfg['slack_add']; nq += 1
        if not (qfrom <= nq <= qto): continue   # split a room into chunks; problems are drawn in the same order
        pf = os.path.join(outdir, f'n{size}_r{room_id}', f'q{nq}.json') if outdir else None
        if pf and os.path.exists(pf): out.append(json.load(open(pf))); continue   # resume: problem already done
        v, q, it = vi_disc(nidx, npr, g, cfg['gamma'])
        t0 = time.time()
        cache = {}
        def succ(pol):
            key = pol.tobytes()
            if key not in cache: cache[key] = exact_success(pol, tidx, tpr, g, s0, H)
            return cache[key]
        vi_s = succ(q.argmax(-1))
        stops, info = run_problem(nidx, npr, g, s0, cfg, [size, room_id, nq], q, succ)
        # first tick from which the exact success stays >= vi - tol until the end of the run (hindsight)
        sc = np.array(info['succ_curve']); okc = sc >= vi_s - cfg['tol']; first = len(sc)
        for i in range(len(sc) - 1, -1, -1):
            if not okc[i]: break
            first = i
        t_reach = info['succ_t'][first] if first < len(sc) else None
        rec = dict(q=nq, L=int(L), H=int(H), vi_it=int(it), sec=time.time() - t0, t_end=info['t_end'], hindsight_agree=info['hindsight'],
                   t_reach=t_reach, vi=vi_s, curve_t=info['succ_t'][::8], curve=[round(x, 4) for x in sc[::8]], rules={})
        for nm, st in stops.items():
            ok = q[np.arange(room.NS), st['pol']] >= q.max(-1) - 1e-3 * np.maximum(q.max(-1), 1e-9) - 1e-6
            rec['rules'][nm] = dict(t=st['t'], cost=st['cost'], nonstop=bool(st.get('nonstop', False)), succ=succ(st['pol']), agree=float(ok[~g].mean()), relerr=st.get('relerr'), relerr90=st.get('relerr90'))
        if pf: os.makedirs(os.path.dirname(pf), exist_ok=True); json.dump(rec, open(pf + '.tmp', 'w')); os.replace(pf + '.tmp', pf)
        out.append(rec); print(json.dumps(dict(room=room_id, q=nq, t_end=info['t_end'], sec=round(rec['sec'], 1), t_reach=rec['t_reach'], ours=rec['rules']['ours']['t'], vi=round(rec['vi'], 4), ours_s=round(rec['rules']['ours']['succ'], 4), rhat=rec['rules'].get('rhat_1.1', {}).get('t'))), flush=True)
    return dict(NS=room.NS, problems=out)


CFG = dict(s11.CFG); CFG.update(mode='adapt', stop_rule='decision', fwd=True, consist=True, min_ticks=0, scale=True, Kper=1.0, max_ticks=4096)
CFG.update(M=4, thin=5, eval_every=20, tol=0.01, budgets=[64, 128, 256, 512, 1024, 2048, 4096], patience=[2, 4, 8, 16, 32, 64], eps=[0.3, 0.1, 0.03, 0.01], rhat=[1.1, 1.05, 1.01])

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--rooms', default='0'); ap.add_argument('--size', type=int, default=16)
    ap.add_argument('--nq', type=int, default=30); ap.add_argument('--rep', type=int, default=10); ap.add_argument('--out', default='dev'); ap.add_argument('--set', default=''); ap.add_argument('--qfrom', type=int, default=1); ap.add_argument('--qto', type=int, default=10**9)
    a = ap.parse_args(); cfg = dict(CFG); cfg.update(s11.SIZE[a.size])
    if a.set: cfg.update(json.loads(a.set))
    cfg['gamma'] = 1 - 1 / (2 * cfg['n']); cfg['K'] = int(cfg['n'] * cfg['Kper'])
    os.makedirs(a.out, exist_ok=True)
    net = s9.train_nn(cfg, np.random.default_rng(0))
    for r in [int(x) for x in a.rooms.split(',')]:
        t0 = time.time(); o = eval_room(r, net, cfg, a.nq, a.rep, a.size, r, a.qfrom, a.qto, a.out); o['sec'] = time.time() - t0
        json.dump(dict(cfg=cfg, size=a.size, room=r, **o), open(os.path.join(a.out, f'n{a.size}_r{r}_q{a.qfrom}-{min(a.qto, a.nq)}.json'), 'w'))
