# s20 (2026-12-18): stopping on the discounted sum of the remaining movement downstream (sims/e22/s20/原因の切り分け_1218.md).
# think() is s16.think unchanged unless cfg['stop'] == 'err'.
import numpy as np
import s16
from math import erf as _erf1
_erf = np.vectorize(_erf1)


def diff_var(net, c2, ref, Vd, gamma):
    """gamma^2 sum_j (P(j|s,c2) - P(j|s,ref))^2 Vd_j for every state s, with the two actions' successor lists merged
    (a successor reached by both actions enters with the difference of its two probabilities)."""
    NS = net.NS; ar = np.arange(NS); W = net.idx.shape[2]
    dP = np.zeros((NS, NS)); rows = np.repeat(ar, W)
    np.add.at(dP, (rows, net.idx[ar, c2].ravel()), net.pr[ar, c2].ravel())
    np.add.at(dP, (rows, net.idx[ar, ref].ravel()), -net.pr[ar, ref].ravel())
    return gamma ** 2 * (dP ** 2) @ Vd


def think(net, st, cfg, D, B, C, flagged):
    if cfg.get('stop') != 'err': return s16.think(net, st, cfg, D, B, C, flagged)
    """e_s = r_s + gamma * sum_j P(j|s,a_s) e_j, a_s read from the values, goals 0; updated one hop per tick together with the
    values (the same propagation as the values themselves). r_s = remaining movement of the state's own average (s17).
    A state is unsettled while e_s > delta m_s. The 'still changing' wave of s17 is kept only if cfg['wave']."""
    tau0 = cfg['tau0']; gamma = cfg['gamma']; g = net.g; ng = ~g; NS = net.NS
    if 'e' not in st: st['e'] = np.zeros(NS)
    st['calm'] = 0   # the expected-loss rule must hold for tau0 ticks within this agent step
    if len(flagged):
        net.n[flagged] = float(tau0)
        st['origin'][flagged] = st['T'] + 1; st['arrive'][flagged] = st['T'] + 1
    flips = 0; used = 0
    while True:
        net.step(); used += 1; st['T'] += 1; T = st['T']
        dec = net.qread(); ar = np.arange(NS)
        if cfg.get('signed', False):   # case A: signed residual read from the averages (fast mean of the sampled target minus m),
            # propagated like the values; settle unless the predicted values m + Delta would change the chosen action by more than noise
            if cfg.get('bread', False):   # residual read from the averages through the model, as qread does: gamma max_a sum_j P m_j - m
                Qr = (net.pr * net.m[net.idx]).sum(-1); b = gamma * Qr.max(-1) - net.m
            else:
                b = net.mf - net.m
            b[g] = 0.0
            D0 = st.get('D', np.zeros(NS))
            if cfg.get('greedy', False):   # Delta of the corrected values themselves: Delta = T(m + Delta) - m (re-optimises downstream)
                Dl = gamma * (net.pr * (net.m + D0)[net.idx]).sum(-1).max(-1) - net.m
            elif cfg.get('nodelta', False):   # ablation (v2): the local residual only, nothing propagated
                Dl = b.copy()
            else:
                Dl = b + gamma * (net.pr[ar, dec] * D0[net.idx[ar, dec]]).sum(-1)
            Dl[g] = 0.0; st['D'] = Dl; st['dD'] = np.abs(Dl - D0)
            Q = (net.pr * net.m[net.idx]).sum(-1); Q2 = (net.pr * (net.m + Dl)[net.idx]).sum(-1)
            if cfg.get('gfix', False): Q2 = gamma * Q2   # s23 E1: the same discount as VQ and as the exact model's Q
            a2 = Q2.argmax(-1); gain = Q2[ar, a2] - Q2[ar, dec]
            net._polD = a2   # action read from the corrected values m + Delta (used when cfg['dread'])
            if cfg.get('signed_var', False):   # noise of Delta propagated the same way (variance, squared weights), read from Wf
                P2 = net.pr ** 2; Vd = st.get('Vd', np.zeros(NS))
                if cfg.get('bread', False):   # noise of the read residual: from the noise of m itself (and its neighbours through P)
                    Wmi = net.Wm * (net.infl() if cfg.get('corr', True) else 1.0); Wfi = Wmi + gamma ** 2 * (P2[ar, dec] * Wmi[net.idx[ar, dec]]).sum(-1)
                elif cfg.get('emp_var', False):   # variance of b measured over time with the state's own averaging length (catches slow, correlated noise)
                    vb = st.get('Vb'); vb = b ** 2 if vb is None else vb + (b ** 2 - vb) / net.n; st['Vb'] = vb; Wfi = vb
                else:
                    Wfi = np.maximum(net.Wf, 0) * (net.infl() if cfg.get('corr', True) else 1.0)
                Vd = Wfi + (0.0 if cfg.get('nodelta', False) else gamma ** 2 * (P2[ar, dec] * Vd[net.idx[ar, dec]]).sum(-1)); Vd[g] = 0.0; st['Vd'] = Vd
                VQ = gamma ** 2 * (P2 * Vd[net.idx]).sum(-1); nz = np.sqrt(VQ[ar, a2] + VQ[ar, dec])
            else:
                nz = np.sqrt(np.maximum(net.Wf, 0))
            st['etot'] = np.where(gain > nz, np.inf, 0.0)
            if cfg.get('ei_stop', False):   # review fix (inversion): expected loss of the current choice under its own uncertainty
                # (expected improvement of the best other action over the chosen one, X ~ N(gap, nz^2)), weighted by the rollout occupancy;
                # stop when this need-weighted expected loss has stopped moving: its change over tau0 ticks is within the change a random walk
                # with the measured tick-to-tick spread would make (no threshold of its own)
                # v2.1 (review): the loss is measured for the action actually taken (a2 = argmax of m+Delta when cfg['dread'], else dec)
                ref = a2 if cfg.get('dread', False) else dec
                Qo = Q2.copy(); Qo[ar, ref] = -np.inf; c2 = Qo.argmax(-1); gp = Q2[ar, c2] - Q2[ar, ref]
                if cfg.get('dvar') == 'diag':   # s23 E2-b: variance of the difference, successors shared by the two actions cancel
                    # gamma^2 sum_j (P(j|s,c2) - P(j|s,ref))^2 Vd_j (successors independent: the diagonal approximation)
                    sg = np.sqrt(diff_var(net, c2, ref, Vd, gamma))
                else:
                    sg = np.sqrt(VQ[ar, c2] + VQ[ar, ref]) if cfg.get('signed_var', False) else nz
                sg = np.maximum(sg, 1e-12); zz = gp / sg
                ei = gp * 0.5 * (1.0 + _erf(zz / np.sqrt(2.0))) + sg * np.exp(-0.5 * zz * zz) / np.sqrt(2.0 * np.pi)
                w = np.where(ng, net.occ, 0.0); w = w / max(w.sum(), 1e-300); Lx = float((w * ei).sum())
                # window: tau0, or (cfg 'ei_path') the mean rollout length from the current state, 1/occ(s0) -- a correction needs about
                # that many ticks (one hop per tick) to cross the path the agent will take
                # the window follows the network's current rollout length (fixing it at the start of the call was tried in v2.1 and
                # is wrong here: right after the agent moves, occ(s0) still holds the old average, so 1/occ(s0) is far too large)
                win = max(tau0, int(np.ceil(1.0 / max(net.occ[net.s0], 1e-12)))) if cfg.get('ei_path', False) else tau0
                hist = st.setdefault('Lh', []); hist.append(Lx)
                if len(hist) > win + 1: del hist[:len(hist) - win - 1]
                done = False
                if used > win:
                    dd = np.diff(hist); sdd = float(dd.std()) if len(dd) > 1 else 0.0
                    done = abs(hist[-1] - hist[0]) <= sdd * np.sqrt(win)
                st['Lx'] = Lx
                if cfg.get('debug') == 2 and (done or used >= D):
                    s0 = net.s0; print('DBG3 T', st['T'], 's', s0, 'used', used, 'dec', int(dec[s0]), 'c2', int(c2[s0]), 'gp %.5f sg %.5f ei %.2e w %.3f L %.2e' % (gp[s0], sg[s0], ei[s0], w[s0], Lx), flush=True)
                if done or used >= D:
                    s0 = net.s0
                    # s23 diagnosis: the noise of the difference at s0 under both variance forms, for every action pair (read only)
                    A = net.pr.shape[1]; Pa = np.zeros((A, NS)); np.add.at(Pa, (np.repeat(np.arange(A), net.idx.shape[2]), net.idx[s0].ravel()), net.pr[s0].ravel())
                    sd_sum = np.sqrt(VQ[s0][:, None] + VQ[s0][None, :]); dP = Pa[:, None, :] - Pa[None, :, :]; sd_diag = gamma * np.sqrt((dP ** 2 * Vd[None, None, :]).sum(-1))
                    net._dbg_pairs = dict(Q2=Q2[s0].tolist(), sd_sum=sd_sum.tolist(), sd_diag=sd_diag.tolist())
                    net._dbg = dict(gp=float(gp[s0]), sg=float(sg[s0]), c2=int(c2[s0]), ref=int(ref[s0]), win=int(win), L=Lx,
                                                 rl=float(1.0 / max(net.occ[s0], 1e-12)))
                    st['Lh'] = []
                    look = ng & (net.occ > 0); st['last'] = dict(look=look, settled=np.ones(NS, bool), by_rule=bool(done))
                    return dict(ticks=used, deadline=not done, flips=flips, missed=0.0)
                continue
            if cfg.get('need_stop', False):   # stop on the expected loss along where the agent will go, weighted by the rollout occupancy
                w = np.where(ng, net.occ, 0.0); w = w / max(w.sum(), 1e-300)
                sw = (a2 != dec) & ng; Lx = float((w * np.where(sw, gain, 0.0)).sum())
                sdL = float(np.sqrt((w ** 2 * np.where(sw, nz ** 2, 0.0)).sum()))
                calm = Lx <= sdL
                if cfg.get('dconv', False):   # and the correction itself has stopped moving where the agent goes (per-tick change below m's own noise)
                    nzm = np.sqrt(net.Wm * (net.infl() if cfg.get('corr', True) else 1.0)); calm = calm and bool((st['dD'] <= nzm)[w > 0].all())
                st['calm'] = st.get('calm', 0) + 1 if calm else 0
                st['Lx'] = Lx; st['sdL'] = sdL
                if len(flagged) and used == 1: st['calm'] = 0
                done = st['calm'] >= tau0
                if done or used >= D:
                    look = ng & (net.occ > 0); st['last'] = dict(look=look, settled=np.ones(NS, bool), by_rule=bool(done))
                    if cfg.get('debug') == 2:
                        s0 = net.s0; print('DBG2 T', st['T'], 's', s0, 'used', used, 'dec', int(dec[s0]), 'a2', int(a2[s0]), 'Q', np.round(Q[s0], 5), 'Q2', np.round(Q2[s0], 5),
                              'nz %.5f w %.3f L %.2e sdL %.2e Vd %.2e Wm %.2e n %.0f' % (nz[s0], w[s0], Lx, sdL, st['Vd'][s0], net.Wm[s0], net.n[s0]), flush=True)
                    elif cfg.get('debug'):
                        Qm = (net.pr * net.m[net.idx]).sum(-1); Tm = gamma * Qm.max(-1); Tm[g] = 1.0; bt = (Tm - net.m)[ng]; bb = b[ng]
                        print('DBG ticks', used, 'L %.2e sdL %.2e' % (Lx, sdL), 'corr(b,Tm-m) %.2f' % float(np.corrcoef(bb, bt)[0, 1]),
                              'sd b %.3f sd Tm-m %.3f mean b %.4f mean Tm-m %.4f' % (bb.std(), bt.std(), bb.mean(), bt.mean()), 'gamma %.4f' % gamma, flush=True)
                    return dict(ticks=used, deadline=not done, flips=flips, missed=0.0)
                continue
            U = (a2 != dec) & (gain > nz) & ng
            st['origin'][U] = T; st['arrive'][U] = T
            settled = (T - st['arrive']) >= tau0
            look = ng & ((net.occ >= cfg['occ_frac'] * net.occ.max()) if B else True)
            done = settled[look].all()
            if done or used >= D:
                st['last'] = dict(look=look, settled=settled, by_rule=bool(done))
                if cfg.get('debug'):
                    bl = look & ~settled
                    print('DBG ticks', used, 'look', int(look.sum()), 'blocking', int(bl.sum()), 'U_now', int((U & look).sum()),
                          'gain/nz med %.2f' % float(np.median((gain / np.maximum(nz, 1e-12))[U & look])) if (U & look).any() else '-',
                          '|D|/m med %.3f' % float(np.median(np.abs(Dl[look]) / np.maximum(net.m[look], 1e-9))),
                          'b mean %.2e sd %.2e' % (float(b[look].mean()), float(b[look].std())), 'nz med %.2e' % float(np.median(nz[look])), flush=True)
                return dict(ticks=used, deadline=not done, flips=flips, missed=0.0)
            continue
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
