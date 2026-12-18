# s20 (2026-12-18): stopping on the discounted sum of the remaining movement downstream (sims/e22/s20/原因の切り分け_1218.md).
# think() is s16.think unchanged unless cfg['stop'] == 'err'.
import numpy as np
import s16


def think(net, st, cfg, D, B, C, flagged):
    if cfg.get('stop') != 'err': return s16.think(net, st, cfg, D, B, C, flagged)
    """e_s = r_s + gamma * sum_j P(j|s,a_s) e_j, a_s read from the values, goals 0; updated one hop per tick together with the
    values (the same propagation as the values themselves). r_s = remaining movement of the state's own average (s17).
    A state is unsettled while e_s > delta m_s. The 'still changing' wave of s17 is kept only if cfg['wave']."""
    tau0 = cfg['tau0']; gamma = cfg['gamma']; g = net.g; ng = ~g; NS = net.NS
    if 'e' not in st: st['e'] = np.zeros(NS)
    if len(flagged):
        net.n[flagged] = float(tau0)
        st['origin'][flagged] = st['T'] + 1; st['arrive'][flagged] = st['T'] + 1
    flips = 0; used = 0
    while True:
        net.step(); used += 1; st['T'] += 1; T = st['T']
        dec = net.qread(); ar = np.arange(NS)
        r = net.resid()
        if cfg.get('emove', False):   # propagate only the trend part; the noise of m itself is counted once, locally
            Wm = net.Wm * (net.infl() if cfg.get('corr', True) else 1.0); noise = np.sqrt(Wm)
            e = (r - noise) + gamma * (net.pr[ar, dec] * st['e'][net.idx[ar, dec]]).sum(-1); e[g] = 0.0; st['e'] = e; etot = e + noise
        else:
            e = r + gamma * (net.pr[ar, dec] * st['e'][net.idx[ar, dec]]).sum(-1); e[g] = 0.0; st['e'] = e; etot = e
        st['etot'] = etot
        if cfg.get('gapstop', False):   # settle when the downstream error cannot change the chosen action, or the top two are tied within noise
            Q = (net.pr * net.m[net.idx]).sum(-1); Qs = np.sort(Q, -1); gap = Qs[:, -1] - Qs[:, -2]
            nz = np.sqrt(net.Wm * (net.infl() if cfg.get('corr', True) else 1.0))
            U = (2 * etot > gap) & (gap > 2 * nz) & ng
        else:
            th = cfg['delta'] * net.m * (D / max(D - (used - 1), 1) if C else 1.0)
            U = (etot > th) & ng
        st['origin'][U] = T; st['arrive'][U] = T
        if cfg.get('wave', True):
            succ_origin = st['origin'][net.idx[ar, dec]].max(-1)
            newer = succ_origin > st['origin']; st['origin'][newer] = succ_origin[newer]; st['arrive'][newer] = T
        settled = (T - st['arrive']) >= tau0
        look = ng & ((net.occ >= cfg['occ_frac'] * net.occ.max()) if B else True)
        done = settled[look].all()
        if done or used >= D:
            unl = ng & ~look
            st['last'] = dict(look=look, settled=settled, by_rule=bool(done))
            return dict(ticks=used, deadline=not done, flips=flips,
                        missed=float((~settled & unl).sum() / max(unl.sum(), 1)) if B else 0.0)
