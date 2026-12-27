"""DW1 stage 1 runner (3x3 grid, exact filter available): one condition (J, SNR, rho) x one instance
x one repeat, all methods, common world and observation-noise streams.

usage: python dw1run.py J snr rho inst rep out.json [methods=all] [T=1000]

For every method, the exact filter (EX) is also run on that method's own observation history, so
the method's predictive law can be compared with the exact predictive law given the same data.
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dw1core import (make_grid, dijkstra_path, obs_field, SNR, prior_h_exact, StateSpace, make_world,
                     FactoredFilter, predict_field_refresh, gibbs_k2, glauber_random, nb_seed)

N = 3
KS_MAIN = [1, 2, 4, 16, 64, 128]
KS_VAR = [1, 16, 128]
L_PFM, M_PFM = 4, 1
ALL_METHODS = (['EX', 'FF', 'FFmf'] + ['WG%d' % k for k in KS_MAIN]
               + ['%s%d' % (v, k) for v in ('WGg', 'WGproj', 'WGp', 'CG') for k in KS_VAR]
               + ['PF%d' % r for r in (16, 64, 256)] + ['PFM%d' % r for r in (16, 64, 256)])
_H_CACHE = {}


def tv(p, q):
    return 0.5 * float(np.abs(p - q).sum())


def systematic(w, rng):
    R = len(w)
    c = np.cumsum(w)
    c[-1] = 1.0
    u = (rng.random_sample() + np.arange(R)) / R
    return np.searchsorted(c, u)


def split_name(m):
    for pre in ('WGproj', 'WGg', 'WGp', 'WG', 'CG', 'PFM', 'PF', 'FFmf', 'FF', 'EX'):
        if m.startswith(pre):
            rest = m[len(pre):]
            return pre, (int(rest) if rest else None)
    raise ValueError(m)


def run(J, snr, rho, inst, rep, methods, T):
    g = make_grid(N)
    E, V = g['E'], N * N
    ptr, idx, order = g['ptr'], g['idx'], g['order']
    if J not in _H_CACHE:
        _H_CACHE[J] = prior_h_exact(g, J)
    h = _H_CACHE[J]
    SS = StateSpace(g, h, J)
    q = SS.q
    lq = np.log(q / (1 - q))
    t0 = np.random.RandomState(10_000 + inst).uniform(1.0, 2.0, E)       # same as TS1-TS4
    a, s = SNR[snr]
    rsw = np.random.RandomState([1, inst, rep])
    x0 = SS.X[rsw.choice(SS.S, p=SS.prior)].copy()
    xs, nflip = make_world(g, h, J, rho, T, x0, rsw)
    noise = np.random.RandomState([2, inst, rep]).normal(0, s, (T, E))  # keyed by (day, edge)
    aptr, anode, aedge, src, dst = g['aptr'], g['anode'], g['aedge'], g['src'], g['dst']

    def path(w):
        return dijkstra_path(w, aptr, anode, aedge, src, dst, V)

    mus = t0[None, :] * (1.0 + a * xs)
    optc = np.array([float(mus[t] @ path(mus[t])) for t in range(T)])
    gam = float(np.exp(-rho))
    lam = rho * E
    q_law = SS.law_of_product(q)

    out = dict(J=J, snr=snr, rho=rho, inst=inst, rep=rep, T=T, h=h, E=E, nflip=nflip,
               q=q.tolist(), methods={})
    for m in methods:
        kind, k = split_name(m)
        seed = [3, inst, rep, sum(ord(ch) * (i + 1) for i, ch in enumerate(m))]
        rng = np.random.RandomState(seed)
        nb_seed(int(rng.randint(2 ** 31 - 1)))
        ops = np.zeros(5, np.int64)
        regret = np.zeros(T)
        d_tv = np.zeros(T); d_me = np.zeros(T); d_mx = np.zeros(T); d_pc = np.zeros(T)
        d_tvpi = np.full(T, np.nan); d_tvnu = np.full(T, np.nan)
        marg = np.zeros((T, E), np.float32); exm = np.zeros((T, E), np.float32)
        ex_post = SS.prior.copy()
        st = {}
        t1 = time.time()
        for t in range(T):
            ex_pred = SS.predict(ex_post, rho) if t > 0 else ex_post
            # ---------------- prediction and predictive law
            if kind == 'EX':
                law = ex_pred
                xsmp = SS.X[rng.choice(SS.S, p=law)].copy()
                ops[0] += SS.S * E; ops[1] += 1
            elif kind in ('FF', 'FFmf'):
                if t == 0:
                    st['ff'] = FactoredFilter(g, h, J, q, meanfield=(kind == 'FFmf'))
                else:
                    st['ff'].predict(rho)
                law = SS.law_of_product(st['ff'].p)
                xsmp = st['ff'].sample(rng)
            elif kind in ('WG', 'WGg', 'WGproj', 'WGp', 'CG'):
                if t == 0:
                    st['D'] = np.zeros(E)
                    st['x'] = (rng.random_sample(E) < q).astype(np.int8)
                    st['nu'] = q_law.copy()
                    ops[1] += E
                else:
                    D = st['D']
                    if kind == 'WGg':
                        D = gam * D
                    elif kind == 'WGproj':
                        D = project_field(SS, h, D, rho, g)
                    else:
                        D = predict_field_refresh(D, q, gam)
                        ops[3] += 3 * E; ops[0] += 4 * E
                    st['D'] = D
                    if kind == 'WGp':
                        st['nu'] = SS.predict(st['nu'], rho)
                        glauber_random(st['x'], lam, h, J, ptr, idx, ops)
                    if kind == 'CG':
                        st['x'] = (rng.random_sample(E) < q).astype(np.int8)
                        st['nu'] = q_law.copy()
                        ops[1] += E
                Hf = h + st['D']
                pi = SS.ising(Hf)
                st['nu'] = SS.sweep_law(st['nu'], Hf, k)
                gibbs_k2(st['x'], Hf, J, ptr, idx, order, k, ops)
                law = st['nu']
                xsmp = st['x'].copy()
                d_tvpi[t] = tv(pi, ex_pred)
                d_tvnu[t] = tv(law, pi)
            elif kind in ('PF', 'PFM'):
                R = k
                if t == 0:
                    st['P'] = SS.X[rng.choice(SS.S, size=R, p=SS.prior)].copy()
                    st['sets'] = {-1: st['P'].copy()}
                    st['win'] = []                      # (day, on, dH) for the last L days
                    st['llc'] = np.zeros((R, 0))        # per-particle log-lik contributions in the window
                else:
                    for r in range(R):
                        glauber_random(st['P'][r], lam, h, J, ptr, idx, ops)
                law = SS.law_of_samples(st['P'])
                xsmp = st['P'][rng.randint(R)].copy()
                ops[1] += 1
            else:
                raise ValueError(m)
            # ---------------- act, observe
            w = t0 * (1.0 + a * xsmp)
            mask = path(w)
            regret[t] = float(mus[t] @ mask) - optc[t]
            on = np.nonzero(mask)[0]
            y = mus[t, on] + noise[t, on]
            dH = obs_field(y, t0[on], a, s)
            # diagnostics before the update (predictive law of the day)
            mm = SS.marg(law); me = SS.marg(ex_pred)
            d_tv[t] = tv(law, ex_pred)
            d_me[t] = float(np.abs(mm - me).mean()); d_mx[t] = float(np.abs(mm - me).max())
            d_pc[t] = float(np.abs(SS.paircov(law) - SS.paircov(ex_pred)).mean())
            marg[t] = mm; exm[t] = me
            # exact filter update on this method's history
            ex_post = ex_pred * np.exp(SS.loglik(on, dH) - SS.loglik(on, dH).max())
            ex_post /= ex_post.sum()
            # ---------------- method update
            if kind in ('FF', 'FFmf'):
                st['ff'].update(on, dH)
            elif kind in ('WG', 'WGg', 'WGproj', 'WGp', 'CG'):
                st['D'] = st['D'].copy()
                st['D'][on] += dH
                ops[0] += len(on)
            elif kind in ('PF', 'PFM'):
                R = k
                llt = st['P'][:, on] @ dH
                ops[0] += R * len(on)
                wts = np.exp(llt - llt.max()); wts /= wts.sum()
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
                                if d >= 1:          # world events happen at the start of days 1, 2, ...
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
        rec = dict(R=float(regret.sum()), Rmean=float(regret.mean()),
                   R2=float(regret[T // 2:].mean()),
                   tv=float(d_tv.mean()), tv2=float(d_tv[T // 2:].mean()),
                   me=float(d_me.mean()), mx=float(d_mx.mean()), pc=float(d_pc.mean()),
                   tvpi=float(np.nanmean(d_tvpi)) if kind in ('WG', 'WGg', 'WGproj', 'WGp', 'CG') else None,
                   tvnu=float(np.nanmean(d_tvnu)) if kind in ('WG', 'WGg', 'WGproj', 'WGp', 'CG') else None,
                   delay=delays(xs, marg), delay_ex=delays(xs, exm),
                   tv_curve=[float(v) for v in d_tv.reshape(20, -1).mean(1)] if T % 20 == 0 else None,
                   ops=[int(v) for v in ops], sec=time.time() - t1)
        if kind in ('FF', 'FFmf'):
            rec['ops'] = [int(v) for v in st['ff'].ops]
        if kind == 'PFM':
            rec['acc'] = float(np.mean(st['acc']))
        out['methods'][m] = rec
    return out


def project_field(SS, h, D, rho, g):
    """WG-proj (idealised, 3x3 only): propagate the marginals of pi(h+D, J) one day with the
    factored-filter ODE, then find the field D' such that pi(h+D', J) has those marginals
    (moment matching by exact enumeration). Not counted in ops (diagnostic variant)."""
    m = SS.marg(SS.ising(h + D))
    ff = FactoredFilter(g, h, SS.J, m)
    ff.predict(rho)
    target = np.clip(ff.p, 1e-9, 1 - 1e-9)
    # Newton iteration on the exponential family: d marg / dD = Cov(x) (exact by enumeration);
    # backtracking keeps the logit-marginal residual decreasing (plain fixed-point steps diverge for J>0)
    lt = np.log(target / (1 - target))
    Dn = D.copy()

    def resid(Dv):
        q = SS.ising(h + Dv)
        cur = np.clip(SS.marg(q), 1e-12, 1 - 1e-12)
        return q, lt - np.log(cur / (1 - cur)), cur

    q, r, cur = resid(Dn)
    for _ in range(100):
        if np.abs(r).max() < 1e-8:
            break
        C = (SS.Xf * q[:, None]).T @ SS.Xf - np.outer(cur, cur)
        # residual in logit units -> marginal units via the diagonal derivative
        dm = r * cur * (1 - cur)
        step = np.linalg.solve(C + 1e-12 * np.eye(len(cur)), dm)
        a = 1.0
        while a > 1e-4:
            q2, r2, cur2 = resid(Dn + a * step)
            if np.abs(r2).max() < np.abs(r).max():
                break
            a *= 0.5
        Dn = Dn + a * step
        q, r, cur = q2, r2, cur2
    return Dn


def delays(xs, marg, cap=100):
    """For each change of a true edge state, days until the predictive marginal is on the correct
    side of 0.5 (capped at `cap`; a change undone before detection counts as `cap`)."""
    T, E = xs.shape
    out = []
    for e in range(E):
        ch = np.nonzero(xs[1:, e] != xs[:-1, e])[0] + 1
        for t in ch:
            v = xs[t, e]
            d = cap
            for u in range(t, min(T, t + cap)):
                if xs[u, e] != v:
                    break
                if (marg[u, e] > 0.5) == (v == 1):
                    d = u - t
                    break
            out.append(d)
    return dict(n=len(out), mean=float(np.mean(out)) if out else None,
                median=float(np.median(out)) if out else None)


def main():
    J, snr, rho, inst, rep = float(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    outp = sys.argv[6]
    methods = ALL_METHODS if len(sys.argv) <= 7 or sys.argv[7] == 'all' else sys.argv[7].split(',')
    T = int(sys.argv[8]) if len(sys.argv) > 8 else 1000
    res = run(J, snr, rho, inst, rep, methods, T)
    json.dump(res, open(outp, 'w'))


if __name__ == '__main__':
    main()
