"""DW1 stage 1B runner (3x3, exact filter available). Changes from stage 1 (plan PLAN_DW1B):
common random numbers per day, repeats, greedy (posterior-mean) controls, a correlation ablation
(WGind), fixed WG-proj, a scalable projected variant (WGsa), particle-filter health, marginal and
decision metrics, and a common-observation replay experiment ('R:' methods).

usage: python dw1brun.py J snr rho inst rep out.json [methods=all] [T=1000]
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dw1core import (make_grid, dijkstra_path, obs_field, SNR, prior_h_exact, StateSpace, make_world,
                     FactoredFilter, predict_field_refresh, gibbs_k2, glauber_random, nb_seed)
from dw1run import tv, systematic, delays

N = 3
L_PFM, M_PFM = 4, 1
CLOSED = ['EX', 'EXg', 'FF', 'FFg', 'FFmf', 'FFmfg', 'WG1', 'WG16', 'WG16g', 'WGind16',
          'WGprojEX16', 'WGproj16', 'WGsa1', 'WGsa16', 'CG1', 'CG16', 'PF256', 'PF1024', 'PFM256']
REPLAY = ['R:' + m for m in ('FF', 'FFmf', 'WG1', 'WG16', 'WGsa1', 'WGsa16', 'WGproj16', 'WGprojEX16', 'CG1')]
ALL_METHODS = CLOSED + REPLAY
CHAIN = ('WG', 'WGind', 'WGprojEX', 'WGproj', 'WGsa', 'CG')
_H_CACHE = {}


def split_name(m):
    replay = m.startswith('R:')
    if replay:
        m = m[2:]
    greedy = m.endswith('g') and not m.startswith('WGg')
    if greedy:
        m = m[:-1]
    for pre in ('WGprojEX', 'WGproj', 'WGind', 'WGsa', 'WG', 'CG', 'PFM', 'PF', 'FFmf', 'FF', 'EX'):
        if m.startswith(pre):
            rest = m[len(pre):]
            return pre, (int(rest) if rest else None), greedy, replay
    raise ValueError(m)


def logit(p):
    return np.log(p / (1 - p))


def project_field(SS, h, D, target, eps=1e-9):
    """Moment matching: find D' with marg(pi(h+D', J)) = target, by Newton with the exact covariance
    (enumeration; diagnostic only). Fixes from stage 1: identity when the target equals the current
    marginals, the same clipping on both sides, saturated coordinates left out of the solve."""
    target = np.clip(target, eps, 1 - eps)
    lt = logit(target)
    Dn = D.copy()

    def resid(Dv):
        q = SS.ising(h + Dv)
        cur = np.clip(SS.marg(q), eps, 1 - eps)
        return q, lt - logit(cur), cur

    q, r, cur = resid(Dn)
    for _ in range(100):
        act = (target > eps) & (target < 1 - eps) & (cur > eps) & (cur < 1 - eps)
        if not act.any() or np.abs(r[act]).max() < 1e-9:
            break
        C = (SS.Xf * q[:, None]).T @ SS.Xf - np.outer(cur, cur)
        Ca = C[np.ix_(act, act)]
        step = np.zeros_like(Dn)
        step[act] = np.linalg.solve(Ca + 1e-14 * np.eye(act.sum()), (r * cur * (1 - cur))[act])
        a, ok = 1.0, False
        while a > 1e-6:
            q2, r2, cur2 = resid(Dn + a * step)
            if np.abs(r2[act]).max() < np.abs(r[act]).max():
                ok = True
                break
            a *= 0.5
        if not ok:
            break
        Dn = Dn + a * step
        q, r, cur = q2, r2, cur2
    return Dn


def run(J, snr, rho, inst, rep, methods, T):
    g = make_grid(N)
    E, V = g['E'], N * N
    ptr, idx, order = g['ptr'], g['idx'], g['order']
    A = np.zeros((E, E))
    for e in range(E):
        A[e, idx[ptr[e]:ptr[e + 1]]] = 1.0
    if J not in _H_CACHE:
        _H_CACHE[J] = prior_h_exact(g, J)
    h = _H_CACHE[J]
    SS = StateSpace(g, h, J)
    q = SS.q
    t0 = np.random.RandomState(10_000 + inst).uniform(1.0, 2.0, E)
    a, s = SNR[snr]
    rsw = np.random.RandomState([1, inst, rep])
    x0 = SS.X[rsw.choice(SS.S, p=SS.prior)].copy()
    xs, nflip = make_world(g, h, J, rho, T, x0, rsw)
    noise = np.random.RandomState([2, inst, rep]).normal(0, s, (T, E))
    aptr, anode, aedge, src, dst = g['aptr'], g['anode'], g['aedge'], g['src'], g['dst']

    def path(w):
        return dijkstra_path(w, aptr, anode, aedge, src, dst, V)

    mus = t0[None, :] * (1.0 + a * xs)
    optc = np.array([float(mus[t] @ path(mus[t])) for t in range(T)])
    gam = float(np.exp(-rho))
    lam = rho * E
    q_law = SS.law_of_product(q)

    out = dict(J=J, snr=snr, rho=rho, inst=inst, rep=rep, T=T, h=h, E=E, nflip=nflip,
               q=q.tolist(), stage='1B', methods={})
    ex_masks = None
    order_m = sorted(methods, key=lambda m: (m != 'EX', m.startswith('R:')))
    for m in order_m:
        kind, k, greedy, replay = split_name(m)
        if replay and ex_masks is None:
            raise RuntimeError('replay needs EX first')
        ops = np.zeros(5, np.int64)
        regret = np.zeros(T); xreg = np.zeros(T)
        d_tv = np.zeros(T); d_me = np.zeros(T); d_mx = np.zeros(T); d_pc = np.zeros(T); d_br = np.zeros(T)
        d_tvpi = np.full(T, np.nan); d_tvnu = np.full(T, np.nan)
        marg = np.zeros((T, E), np.float32); exm = np.zeros((T, E), np.float32)
        masks = np.zeros((T, E), np.int8)
        same_x = []; ess = []; uniq = []
        ex_post = SS.prior.copy()
        st = {}
        prev_x = None
        t1 = time.time()
        for t in range(T):
            # common random numbers: the day's streams depend only on (instance, repeat, day)
            rng = np.random.RandomState([3, inst, rep, t])
            nb_seed(int(np.random.RandomState([4, inst, rep, t]).randint(2 ** 31 - 1)))
            ex_pred = SS.predict(ex_post, rho) if t > 0 else ex_post
            me = SS.marg(ex_pred)
            mhat = None                     # the method's own estimate of predictive marginals
            if kind == 'EX':
                law = ex_pred
                xsmp = SS.X[rng.choice(SS.S, p=law)].copy()
                mhat = me
                ops[0] += SS.S * E; ops[1] += 1
            elif kind in ('FF', 'FFmf'):
                if t == 0:
                    st['ff'] = FactoredFilter(g, h, J, q, meanfield=(kind == 'FFmf'))
                else:
                    st['ff'].predict(rho)
                law = SS.law_of_product(st['ff'].p)
                xsmp = st['ff'].sample(rng)
                mhat = st['ff'].p.copy()
            elif kind in CHAIN:
                if t == 0:
                    st['D'] = np.zeros(E)
                    st['x'] = (rng.random_sample(E) < q).astype(np.int8)
                    st['nu'] = q_law.copy()
                    st['rb'] = q.copy()
                    ops[1] += E
                else:
                    D = st['D']
                    if kind == 'WGprojEX':
                        D = project_field(SS, h, D, me) if rho > 0 else D
                    elif kind == 'WGproj':
                        if rho > 0:
                            ff = FactoredFilter(g, h, J, SS.marg(SS.ising(h + D)))
                            ff.predict(rho)
                            D = project_field(SS, h, D, ff.p)
                    elif kind == 'WGsa':
                        if rho > 0:
                            m0 = np.clip(st['rb'], 1e-12, 1 - 1e-12)
                            ff = FactoredFilter(g, h, J, m0)
                            ff.predict(rho)
                            ops += ff.ops
                            D = D + logit(np.clip(ff.p, 1e-12, 1 - 1e-12)) - logit(m0)
                            ops[3] += 2 * E; ops[0] += 2 * E
                    else:                           # WG, WGind, CG: independent refresh
                        D = predict_field_refresh(D, q, gam)
                        ops[3] += 3 * E; ops[0] += 4 * E
                    st['D'] = D
                    if kind == 'CG':
                        st['x'] = (rng.random_sample(E) < q).astype(np.int8)
                        st['nu'] = q_law.copy()
                        ops[1] += E
                Hf = h + st['D']
                pi = SS.ising(Hf)
                st['nu'] = SS.sweep_law(st['nu'], Hf, k)
                rb = np.zeros(E)
                for _ in range(k):                  # k sweeps, Rao-Blackwellised marginals along the way
                    gibbs_k2(st['x'], Hf, J, ptr, idx, order, 1, ops)
                    rb += 1.0 / (1.0 + np.exp(-np.clip(Hf + J * (A @ st['x']), -500, 500)))
                    ops[3] += E
                st['rb'] = rb / k
                mhat = st['rb'].copy()
                if kind == 'WGind':
                    xsmp = (rng.random_sample(E) < mhat).astype(np.int8)
                    law = SS.law_of_product(mhat)
                else:
                    xsmp = st['x'].copy()
                    law = st['nu']
                d_tvpi[t] = tv(pi, ex_pred)
                d_tvnu[t] = tv(st['nu'], pi)
            elif kind in ('PF', 'PFM'):
                R = k
                if t == 0:
                    st['P'] = SS.X[rng.choice(SS.S, size=R, p=SS.prior)].copy()
                    st['sets'] = {-1: st['P'].copy()}
                    st['win'] = []
                    st['llc'] = np.zeros((R, 0))
                else:
                    for r in range(R):
                        glauber_random(st['P'][r], lam, h, J, ptr, idx, ops)
                law = SS.law_of_samples(st['P'])
                xsmp = st['P'][rng.randint(R)].copy()
                mhat = st['P'].mean(0)
                uniq.append(len({p.tobytes() for p in st['P']}) / R)
                ops[1] += 1
            else:
                raise ValueError(m)
            # ---------------- act
            if replay:
                mask = ex_masks[t]
            elif greedy:
                mask = path(t0 * (1.0 + a * mhat))
            else:
                mask = path(t0 * (1.0 + a * xsmp))
            masks[t] = mask
            regret[t] = float(mus[t] @ mask) - optc[t]
            ec = t0 * (1.0 + a * me)                # expected costs under the exact predictive
            xreg[t] = float(ec @ mask) - float(ec @ path(ec))
            if prev_x is not None:
                same_x.append(float((xsmp == prev_x).mean()))
            prev_x = xsmp
            on = np.nonzero(mask)[0]
            y = mus[t, on] + noise[t, on]
            dH = obs_field(y, t0[on], a, s)
            mm = SS.marg(law)
            d_tv[t] = tv(law, ex_pred)
            d_me[t] = float(np.abs(mm - me).mean()); d_mx[t] = float(np.abs(mm - me).max())
            d_pc[t] = float(np.abs(SS.paircov(law) - SS.paircov(ex_pred)).mean())
            d_br[t] = float(((mm - xs[t]) ** 2).mean())
            marg[t] = mm; exm[t] = me
            ex_post = ex_pred * np.exp(SS.loglik(on, dH) - SS.loglik(on, dH).max())
            ex_post /= ex_post.sum()
            # ---------------- update
            if kind in ('FF', 'FFmf'):
                st['ff'].update(on, dH)
            elif kind in CHAIN:
                st['D'] = st['D'].copy()
                st['D'][on] += dH
                ops[0] += len(on)
                if kind == 'WGsa':
                    # carry the chain's marginal estimate through today's evidence (diagonal step,
                    # exact at J=0), so tomorrow's prediction starts from posterior marginals
                    rbc = np.clip(st['rb'], 1e-12, 1 - 1e-12)
                    rbc[on] = 1.0 / (1.0 + np.exp(-np.clip(logit(rbc[on]) + dH, -500, 500)))
                    st['rb'] = rbc
                    ops[3] += 2 * len(on); ops[0] += len(on)
            elif kind in ('PF', 'PFM'):
                R = k
                llt = st['P'][:, on] @ dH
                ops[0] += R * len(on)
                wts = np.exp(llt - llt.max()); wts /= wts.sum()
                ess.append(1.0 / (R * float((wts ** 2).sum())))
                ops[3] += R
                ia = systematic(wts, rng)
                st['P'] = st['P'][ia].copy()
                if kind == 'PFM':
                    llc = np.concatenate([st['llc'], llt[:, None]], axis=1)[ia]
                    st['win'].append((t, on, dH))
                    if len(st['win']) > L_PFM:
                        st['win'].pop(0)
                        llc = llc[:, 1:]
                    bday = t - L_PFM
                    bset = st['sets'][bday if bday >= 0 else -1]
                    acc = 0
                    for r in range(R):
                        for _ in range(M_PFM):
                            xprop = bset[rng.randint(R)].copy()
                            newc = np.zeros(len(st['win']))
                            for j, (d, on_d, dH_d) in enumerate(st['win']):
                                if d >= 1:
                                    glauber_random(xprop, lam, h, J, ptr, idx, ops)
                                newc[j] = xprop[on_d] @ dH_d
                                ops[0] += len(on_d)
                            if np.log(rng.random_sample() + 1e-300) < newc.sum() - llc[r].sum():
                                st['P'][r] = xprop
                                llc[r] = newc
                                acc += 1
                            ops[1] += 2
                    st['llc'] = llc
                    st.setdefault('acc', []).append(acc / (R * M_PFM))
                st['sets'][t] = st['P'].copy()
                st['sets'].pop(t - L_PFM - 1, None)
        if m == 'EX':
            ex_masks = masks.copy()
        sw = float(np.mean(np.any(masks[1:] != masks[:-1], axis=1)))
        rec = dict(Rmean=float(regret.mean()), R2=float(regret[T // 2:].mean()),
                   xreg=float(xreg.mean()),
                   tv=float(d_tv.mean()), tv2=float(d_tv[T // 2:].mean()),
                   me=float(d_me.mean()), mx=float(d_mx.mean()), pc=float(d_pc.mean()),
                   brier=float(d_br.mean()), switch=sw, same_x=float(np.mean(same_x)),
                   tvpi=float(np.nanmean(d_tvpi)) if kind in CHAIN else None,
                   tvnu=float(np.nanmean(d_tvnu)) if kind in CHAIN else None,
                   tv_max=float(d_tv.max()),
                   tvpi_max=float(np.nanmax(d_tvpi)) if kind in CHAIN else None,
                   delay=delays(xs, marg), delay_ex=delays(xs, exm),
                   ops=[int(v) for v in ops], sec=time.time() - t1)
        if kind in ('FF', 'FFmf'):
            rec['ops'] = [int(v) for v in st['ff'].ops]
        if kind in ('PF', 'PFM'):
            rec['ess'] = float(np.mean(ess)); rec['uniq'] = float(np.mean(uniq))
        if kind == 'PFM':
            rec['acc'] = float(np.mean(st['acc']))
        out['methods'][m] = rec
    return out


def main():
    J, snr, rho, inst, rep = float(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    outp = sys.argv[6]
    methods = ALL_METHODS if len(sys.argv) <= 7 or sys.argv[7] == 'all' else sys.argv[7].split(',')
    T = int(sys.argv[8]) if len(sys.argv) > 8 else 1000
    json.dump(run(J, snr, rho, inst, rep, methods, T), open(outp, 'w'))


if __name__ == '__main__':
    main()
