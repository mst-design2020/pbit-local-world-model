"""PLAN P2 v1.1, stage 0: the achievable gain when the Glauber rate k0 switches unannounced (exact filters only).

World: the H1 v2.4 world (code/phys/h1.py) with one change: k0 switches between k_slow and k_fast
(k_slow * k_fast = 1) as a symmetric two-state continuous-time Markov chain with rate lambda_sw.
Because Q(k) = k Q1 (Q1 = generator at k0 = 1), propagating for time t at rate k equals propagating Q1 for k t,
and a path with varying k propagates Q1 for the integral of k (used by the 'knows' filter).

Filters (all exact on the 2^16 states):
  knows  : told the true k0(t) path (propagates Q1 for the integral of k over each gap)
  bayes  : joint over (x, regime), 2 x 2^16, knows lambda_sw, k_slow, k_fast; uniformization with
           Lambda = k_fast * Lambda1 + lambda_sw
  fixed  : one fixed khat from a 9-point log grid on [k_slow, k_fast]
  prior  : stationary law (the same for every k)
Also per combination: PF-fixed (bootstrap, N = 128, exact Glauber proposals at the selected khat) to measure
E_PF, and, in worlds with k0 fixed at k_slow or k_fast, the per-observation Fisher information of log k
(central difference of the exact filter's mean log-likelihood) and the grid argmax (direction check).

Numbers come from results/phys/p2_ranges.json.  Usage:
  python code/phys/p2_stage0.py --test        # consistency checks (short runs)
  python code/phys/p2_stage0.py --run         # stage 0 on the dev seeds -> results/phys/p2_stage0_runs.json
  python code/phys/p2_stage0.py --summarize   # gate and selection -> results/phys/p2_stage0_summary.json
"""
import json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import h1  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CFG = json.load(open(os.path.join(ROOT, 'results/phys/p2_ranges.json')))
RUNS = os.path.join(ROOT, 'results/phys/p2_stage0_runs.json')
SUMM = os.path.join(ROOT, 'results/phys/p2_stage0_summary.json')


def beta_of(cfg):
    return h1.BETA_C if cfg['world']['beta'] == 'beta_c' else float(cfg['world']['beta'])


def rates(c, cfg=CFG):
    pr = cfg['switching']['k_slow_times_k_fast']
    return np.sqrt(pr / c), np.sqrt(pr * c)                     # k_slow * k_fast = pr, k_fast / k_slow = c


# ---------------------------------------------------------------- world with a switching rate
def simulate_switch_world(c, lam, T, seed, init_regime=None, cfg=CFG):
    """Returns the H1 world dict plus 'keff' (integral of k over each observation gap), 'reg' (regime at each
    observation), 'sw_t' (switch times) and 'sw_to' (regime entered)."""
    wc = cfg['world']; L, m_obs, q, r_obs = wc['L'], wc['m_obs'], wc['q'], wc['r_obs']
    beta = beta_of(cfg); ks = rates(c)
    rng = np.random.default_rng([seed, 7])
    n = L * L; nb = h1.lattice(L); sens = h1.sensors(L, m_obs)
    S = h1.all_states(n); pi = h1.stationary(S, nb, beta)
    s = S[rng.choice(len(pi), p=pi)].copy()
    r = int(rng.integers(2)) if init_regime is None else int(init_regime)
    t = 0.0; times, ys, truth, keff, reg, sw_t, sw_to = [], [], [], [], [], [], []
    next_sw = t + (rng.exponential(1.0 / lam) if lam > 0 else np.inf)
    while True:
        gap = rng.exponential(1.0 / r_obs)
        if t + gap > T:
            break
        t_end = t + gap; ke = 0.0; tc = t
        while True:
            seg_end = min(next_sw, t_end)
            dt = seg_end - tc
            nev = rng.poisson(n * ks[r] * dt)
            h1._glauber_events(s, nb, beta, nev, rng.random(nev), rng.random(nev))
            ke += ks[r] * dt; tc = seg_end
            if next_sw <= t_end:
                r = 1 - r; sw_t.append(next_sw); sw_to.append(r)
                next_sw = tc + rng.exponential(1.0 / lam)
            else:
                break
        t = t_end
        flip = rng.random(len(sens)) < q
        y = np.where(flip, -s[sens], s[sens]).astype(np.int8)
        times.append(t); ys.append(y); truth.append(s.copy()); keff.append(ke); reg.append(r)
    return dict(t=np.array(times), y=np.array(ys), truth=np.array(truth), sens=sens, nb=nb, L=L, n=n, q=q,
                beta=beta, m_obs=m_obs, r_obs=r_obs, keff=np.array(keff), reg=np.array(reg),
                sw_t=np.array(sw_t), sw_to=np.array(sw_to), c=c, lam=lam, k=ks)


# ---------------------------------------------------------------- shared exact machinery
class Exact:
    def __init__(self, W):
        self.S = h1.all_states(W['n'])
        self.pi = h1.stationary(self.S, W['nb'], W['beta'])
        Q, ex = h1.generator(self.S, W['nb'], W['beta'])        # h1.K0 = 1 -> Q1
        self.U1 = h1.Uniformizer(Q, ex)
        self.Lam1 = self.U1.Lam
        self.Q1T = Q.T.tocsr(); self.ex1 = ex
        self.Ssens = self.S[:, W['sens']]; self.bitp = (self.S > 0).astype(float)
        self.hid = h1.hidden_sites(W)

    def lik(self, W, k):
        return np.prod(np.where(self.Ssens == W['y'][k][None, :], 1 - W['q'], W['q']), axis=1)

    def hidden_loss(self, W, k, p):
        m = (self.bitp.T @ p)[self.hid]; tr = W['truth'][k][self.hid] > 0
        return float(np.mean(-np.log(np.clip(np.where(tr, m, 1 - m), 1e-300, None))))

    def q1_apply(self, v):                                      # row vector v times Q1
        return self.Q1T @ v - self.ex1 * v

    def propagate_aug(self, plo, phi, t, klo, khi, lam, tol=1e-13):
        if t <= 0:
            return plo, phi
        Lam = khi * self.Lam1 + lam
        a = Lam * t
        kmax = int(a + 10 * np.sqrt(a) + 30)
        logw = -a; w = np.exp(logw)
        olo, ohi = w * plo, w * phi; vlo, vhi = plo, phi; acc = w; j = 0
        while j < kmax and 1 - acc > tol:
            j += 1
            glo = klo * self.q1_apply(vlo) + lam * (vhi - vlo)
            ghi = khi * self.q1_apply(vhi) + lam * (vlo - vhi)
            vlo = vlo + glo / Lam; vhi = vhi + ghi / Lam
            logw += np.log(a) - np.log(j); w = np.exp(logw)
            olo = olo + w * vlo; ohi = ohi + w * vhi; acc += w
        z = olo.sum() + ohi.sum()
        return olo / z, ohi / z


def run_single_rate(E, W, scale):
    """Exact filter that propagates Q1 for scale[k] over gap k (fixed khat: khat*gap; knows: keff)."""
    p = E.pi.copy(); Ls, Lh = [], []
    for k in range(len(W['t'])):
        p = E.U1.propagate(p, scale[k])
        lik = E.lik(W, k); pred = float(p @ lik); Ls.append(-np.log(pred))
        p = p * lik / pred; Lh.append(E.hidden_loss(W, k, p))
    return np.array(Ls), np.array(Lh)


def run_bayes(E, W, lam, init=(0.5, 0.5)):
    klo, khi = W['k']
    plo = init[0] * E.pi.copy(); phi = init[1] * E.pi.copy()
    Ls, Lh, pfast = [], [], []; tp = 0.0
    for k in range(len(W['t'])):
        plo, phi = E.propagate_aug(plo, phi, W['t'][k] - tp, klo, khi, lam); tp = W['t'][k]
        lik = E.lik(W, k); pred = float(plo @ lik + phi @ lik); Ls.append(-np.log(pred))
        plo = plo * lik / pred; phi = phi * lik / pred
        Lh.append(E.hidden_loss(W, k, plo + phi)); pfast.append(float(phi.sum()))
    return np.array(Ls), np.array(Lh), np.array(pfast)


def prior_losses(E, W):
    Ls, Lh = [], []
    mp = (E.bitp.T @ E.pi)[E.hid]
    for k in range(len(W['t'])):
        Ls.append(-np.log(float(E.pi @ E.lik(W, k))))
        tr = W['truth'][k][E.hid] > 0
        Lh.append(float(np.mean(-np.log(np.where(tr, mp, 1 - mp)))))
    return np.array(Ls), np.array(Lh)


def rise_times(W, pfast):
    """For each switch: time from the switch to the first observation at which the bayes filter puts > 1/2 on the
    regime entered; censored if the next switch comes first."""
    out, cens, pre = [], 0, 0
    for i, (ts, to) in enumerate(zip(W['sw_t'], W['sw_to'])):
        t_next = W['sw_t'][i + 1] if i + 1 < len(W['sw_t']) else np.inf
        before = np.where(W['t'] < ts)[0]
        if len(before) and (pfast[before[-1]] > 0.5) == (to == 1):
            pre += 1                                            # already on the new side before the switch: not timed
            continue
        idx = np.where((W['t'] > ts) & (W['t'] < t_next))[0]
        hit = [j for j in idx if (pfast[j] > 0.5) == (to == 1)]
        if hit:
            out.append(float(W['t'][hit[0]] - ts))
        else:
            cens += 1
    return out, cens, pre


# ---------------------------------------------------------------- PF at a fixed khat (bootstrap, as H1)
def run_pf_fixed(W, N, seed, khat):
    rng = np.random.default_rng([seed, 11])
    n, q, sens, nb, beta = W['n'], W['q'], W['sens'], W['nb'], W['beta']
    hid = h1.hidden_sites(W)
    S0 = h1.all_states(n); pi = h1.stationary(S0, nb, beta)
    P = S0[np.random.default_rng([seed, 10]).choice(len(pi), size=N, p=pi)].copy()
    tp = 0.0; Ls, Lh = [], []
    for k in range(len(W['t'])):
        gap = W['t'][k] - tp; tp = W['t'][k]
        nev = rng.poisson(n * khat * gap, size=N).astype(np.int64)
        h1._pf_propagate(P, nb, beta, nev, int(rng.integers(2 ** 31 - 1)))
        lik = np.prod(np.where(P[:, sens] == W['y'][k][None, :], 1 - q, q), axis=1)
        Ls.append(-np.log(lik.mean())); w = lik / lik.sum()
        Wp = (w[:, None] * (P[:, hid] > 0)).sum(0); pc = (N * Wp + 0.5) / (N + 1)
        tr = W['truth'][k][hid] > 0
        Lh.append(float(np.mean(-np.log(np.where(tr, pc, 1 - pc)))))
        cs = np.cumsum(w); cs[-1] = 1.0
        P = P[np.searchsorted(cs, (rng.random() + np.arange(N)) / N)].copy()
    return np.array(Ls), np.array(Lh)


# ---------------------------------------------------------------- jobs
def khat_grid(c, cfg=CFG):
    klo, khi = rates(c)
    return np.exp(np.linspace(np.log(klo), np.log(khi), cfg['stage0']['khat_grid_points']))


def check_grid(c, cfg=CFG):
    """Wider grid for the direction check, so that the true k is not at an end."""
    klo, khi = rates(c); f = cfg['stage0']['check_grid_factor']
    return np.exp(np.linspace(np.log(klo / f), np.log(khi * f), cfg['stage0']['check_grid_points']))


def job_main(args):
    c, lam, seed = args
    T = CFG['world']['T_tau']; t0 = time.time()
    W = simulate_switch_world(c, lam, T, seed)
    E = Exact(W)
    gaps = np.diff(np.concatenate([[0.0], W['t']]))
    out = dict(c=c, lam=lam, seed=seed, n_obs=int(len(W['t'])), n_switch=int(len(W['sw_t'])))
    out['prior_s'], out['prior_h'] = [float(x.mean()) for x in prior_losses(E, W)]
    s, h = run_single_rate(E, W, W['keff']); out['knows_s'], out['knows_h'] = float(s.mean()), float(h.mean())
    s, h, pf = run_bayes(E, W, lam); out['bayes_s'], out['bayes_h'] = float(s.mean()), float(h.mean())
    rt, cens, pre = rise_times(W, pf); out['rise_times'] = rt; out['rise_censored'] = cens; out['rise_pre'] = pre
    out['fixed_s'], out['fixed_h'] = [], []
    for kh in khat_grid(c):
        s, h = run_single_rate(E, W, kh * gaps); out['fixed_s'].append(float(s.mean())); out['fixed_h'].append(float(h.mean()))
    out['sec'] = time.time() - t0
    return out


def job_pf(args):
    c, lam, seed, khat, rep = args
    W = simulate_switch_world(c, lam, CFG['world']['T_tau'], seed)
    s, h = run_pf_fixed(W, CFG['stage0']['pf_N'], 1000 * seed + rep, khat)
    return dict(c=c, lam=lam, seed=seed, khat=khat, rep=rep, pf_s=float(s.mean()), pf_h=float(h.mean()))


def job_fisher(args):
    """World with k0 fixed at one regime (lambda = 0): mean log-lik at k*exp(-d), k, k*exp(+d) and on the grid."""
    c, regime, seed = args
    d = CFG['stage0']['fisher_delta_logk']
    W = simulate_switch_world(c, 0.0, CFG['stage0']['fixed_world_T_tau'], seed, init_regime=regime)
    E = Exact(W); gaps = np.diff(np.concatenate([[0.0], W['t']])); k = W['k'][regime]
    ll = {}
    for tag, kh in (('m', k * np.exp(-d)), ('0', k), ('p', k * np.exp(d))):
        s, _ = run_single_rate(E, W, kh * gaps); ll[tag] = -float(s.mean())
    grid = []
    for kh in check_grid(c):
        s, _ = run_single_rate(E, W, kh * gaps); grid.append(-float(s.mean()))
    I = -(ll['p'] + ll['m'] - 2 * ll['0']) / d ** 2
    return dict(c=c, regime=regime, seed=seed, n_obs=int(len(W['t'])), ll=ll, fisher=I, grid_ll=grid,
                grid_argmax=int(np.argmax(grid)), k_true=float(k), k_argmax=float(check_grid(c)[int(np.argmax(grid))]))


# ---------------------------------------------------------------- tests
def run_tests():
    T = 150.0; ok = True
    # 1) lambda = 0, fixed initial regime: bayes with that regime = fixed at that k = h1.run_exact with K0 = k
    for c in (16,):
        for reg in (0, 1):
            W = simulate_switch_world(c, 0.0, T, 3, init_regime=reg)
            E = Exact(W); k = W['k'][reg]; gaps = np.diff(np.concatenate([[0.0], W['t']]))
            sf, hf = run_single_rate(E, W, k * gaps)
            init = (1.0, 0.0) if reg == 0 else (0.0, 1.0)
            sb, hb, _ = run_bayes(E, W, 0.0, init=init)
            old = h1.K0; h1.K0 = k
            try:
                Q, ex = h1.generator(E.S, W['nb'], W['beta']); U = h1.Uniformizer(Q, ex)
                R = h1.run_exact(W, S=E.S, U=U, pi=E.pi)
            finally:
                h1.K0 = old
            d1 = np.max(np.abs(sf - sb)); d2 = np.max(np.abs(sf - R['exact_s'])); d3 = np.max(np.abs(hf - R['exact_h']))
            print(f'lambda->0 c={c} regime={reg} k={k:.3f}: |fixed-bayes|={d1:.2e} |fixed-h1|={d2:.2e} hidden {d3:.2e}')
            ok &= d1 < 1e-8 and d2 < 1e-8 and d3 < 1e-8
    # 2) keff equals k * gap when lambda = 0
    W = simulate_switch_world(4, 0.0, 50.0, 5, init_regime=1)
    gaps = np.diff(np.concatenate([[0.0], W['t']]))
    d = np.max(np.abs(W['keff'] - W['k'][1] * gaps)); print(f'keff check {d:.2e}'); ok &= d < 1e-9
    # 3) switching world: expected ordering on a short run (reported; a single seed may violate it)
    W = simulate_switch_world(64, 0.02, T, 4)
    E = Exact(W); gaps = np.diff(np.concatenate([[0.0], W['t']]))
    sk, _ = run_single_rate(E, W, W['keff']); sb, _, pf = run_bayes(E, W, 0.02)
    sfix = [run_single_rate(E, W, kh * gaps)[0].mean() for kh in khat_grid(64)]
    print(f'order (one seed, T={T}): knows {sk.mean():.4f} bayes {sb.mean():.4f} best fixed {min(sfix):.4f}; switches {len(W["sw_t"])}')
    # 4) augmented propagation conserves mass and matches a dense expm on a tiny check of the regime marginal
    plo, phi = E.propagate_aug(0.5 * E.pi, 0.5 * E.pi, 3.0, *W['k'], 0.3)
    want = 0.5  # symmetric switching from (1/2, 1/2) stays (1/2, 1/2)
    print(f'regime marginal after 3 tau: {phi.sum():.12f} (want {want})'); ok &= abs(phi.sum() - want) < 1e-9
    plo, phi = E.propagate_aug(E.pi, 0 * E.pi, 2.0, *W['k'], 0.3)
    want = 0.5 * (1 - np.exp(-2 * 0.3 * 2.0))
    print(f'regime marginal from slow: {phi.sum():.12f} (want {want:.12f})'); ok &= abs(phi.sum() - want) < 1e-9
    print('ALL PASS' if ok else 'FAIL'); return ok


# ---------------------------------------------------------------- run and summarize
def run_all():
    from multiprocessing import Pool
    st = CFG['stage0']; seeds = st['dev_world_seeds']
    combos = [(c, lam) for c in CFG['switching']['contrast_c'] for lam in CFG['switching']['lambda_sw']]
    res = json.load(open(RUNS)) if os.path.exists(RUNS) else dict(main=[], fisher=[], pf=[])
    done_m = {(r['c'], r['lam'], r['seed']) for r in res['main']}
    done_f = {(r['c'], r['regime'], r['seed']) for r in res['fisher']}
    jobs_m = [(c, lam, s) for c, lam in combos for s in seeds if (c, lam, s) not in done_m]
    jobs_f = [(c, reg, s) for c in CFG['switching']['contrast_c'] for reg in (0, 1) for s in seeds if (c, reg, s) not in done_f]
    jobs_m.sort(key=lambda j: -j[0]); jobs_f.sort(key=lambda j: -j[0] * (j[1] + 0.01))
    def save():
        json.dump(res, open(RUNS + '.tmp', 'w')); os.replace(RUNS + '.tmp', RUNS)
    with Pool(int(CFG['stage0']['workers'])) as pool:
        for r in pool.imap_unordered(job_main, jobs_m):
            res['main'].append(r); save(); print('main', r['c'], r['lam'], r['seed'], f"{r['sec']:.0f}s", flush=True)
        for r in pool.imap_unordered(job_fisher, jobs_f):
            res['fisher'].append(r); save(); print('fisher', r['c'], r['regime'], r['seed'], flush=True)
        # PF-fixed at the selected khat of each combination (selection uses the dev seeds' sensor loss)
        jobs_p = []
        done_p = {(r['c'], r['lam'], r['seed'], r['rep']) for r in res['pf']}
        for c, lam in combos:
            rows = [r for r in res['main'] if r['c'] == c and r['lam'] == lam]
            j = int(np.argmin(np.mean([r['fixed_s'] for r in rows], axis=0)))
            kh = float(khat_grid(c)[j])
            jobs_p += [(c, lam, s, kh, rep) for s in seeds for rep in range(st['pf_replicates']) if (c, lam, s, rep) not in done_p]
        for r in pool.imap_unordered(job_pf, jobs_p):
            res['pf'].append(r); save(); print('pf', r['c'], r['lam'], r['seed'], r['rep'], flush=True)
    print('done')


def summarize():
    res = json.load(open(RUNS)); st = CFG['stage0']; out = dict(combos={})
    for c in CFG['switching']['contrast_c']:
        for lam in CFG['switching']['lambda_sw']:
            rows = sorted([r for r in res['main'] if r['c'] == c and r['lam'] == lam], key=lambda r: r['seed'])
            j = int(np.argmin(np.mean([r['fixed_s'] for r in rows], axis=0))); kh = float(khat_grid(c)[j])
            jh = int(np.argmin(np.mean([r['fixed_h'] for r in rows], axis=0)))   # hidden side: its own best fixed khat
            jj = dict(s=j, h=jh)
            per = dict(s=[], h=[], s_nats=[], h_nats=[])
            for r in rows:
                for o in ('s', 'h'):
                    G = r[f'fixed_{o}'][jj[o]] - r[f'bayes_{o}']; D = r[f'prior_{o}'] - r[f'bayes_{o}']
                    per[o].append(G / D); per[f'{o}_nats'].append(G)
            pf = [r for r in res['pf'] if r['c'] == c and r['lam'] == lam]
            epf = {}
            for o in ('s', 'h'):
                vals = []
                for r in rows:
                    reps = [p[f'pf_{o}'] for p in pf if p['seed'] == r['seed']]
                    if reps:
                        vals.append((np.mean(reps) - r[f'fixed_{o}'][j]) / (r[f'prior_{o}'] - r[f'bayes_{o}']))
                epf[o] = float(np.median(vals)) if vals else None
            fi = [f for f in res['fisher'] if f['c'] == c]
            I = {reg: float(np.median([f['fisher'] for f in fi if f['regime'] == reg])) for reg in (0, 1)} if fi else {}
            need = {reg: st['fisher_catchup_multiple'] * np.log(c) ** 2 / I[reg] if I.get(reg, 0) > 0 else np.inf for reg in I}
            dwell_obs = CFG['world']['r_obs'] / lam
            argmax_ok = {reg: [f['grid_argmax'] for f in fi if f['regime'] == reg] for reg in (0, 1)} if fi else {}
            rt = sum([r['rise_times'] for r in rows], []); cens = sum(r['rise_censored'] for r in rows)
            pre = sum(r.get('rise_pre', 0) for r in rows)
            med = {o: float(np.median(per[o])) for o in ('s', 'h')}
            medn = {o: float(np.median(per[f'{o}_nats'])) for o in ('s', 'h')}
            floor = {o: (max(st['gate_fraction_floor'], st['gate_fraction_pf_multiple'] * epf[o]) if epf[o] is not None else None)
                     for o in ('s', 'h')}
            c1 = all(floor[o] is not None and med[o] >= floor[o] for o in ('s', 'h'))   # no PF result -> fails
            c2 = all(medn[o] >= st['gate_nats_floor'] for o in ('s', 'h'))
            c3 = bool(need) and all(need[reg] <= dwell_obs for reg in need)
            out['combos'][f'{c}|{lam}'] = dict(
                khat_selected=kh, khat_index=j, khat_selected_hidden=float(khat_grid(c)[jh]), khat_index_hidden=jh, G_frac=med, G_frac_per_seed=per['s'], G_frac_h_per_seed=per['h'],
                G_nats=medn, E_PF=epf, floor=floor, fisher=I, catchup_obs=need, dwell_obs=dwell_obs,
                grid_argmax=argmax_ok, k_argmax_vs_true={reg: [(f['k_argmax'], f['k_true']) for f in fi if f['regime'] == reg] for reg in (0, 1)}, rise_time_median=float(np.median(rt)) if rt else None, rise_censored=cens, rise_pre=pre,
                rise_n=len(rt), knows_minus_bayes_s=float(np.median([r['knows_s'] - r['bayes_s'] for r in rows])),
                order_ok_per_seed=[r['knows_s'] <= r['bayes_s'] <= min(r['fixed_s']) for r in rows],
                cond1=c1, cond2=c2, cond3=c3, passes=c1 and c2 and c3)
    ok = {k: v for k, v in out['combos'].items() if v['passes']}
    out['primary'] = max(ok, key=lambda k: ok[k]['G_frac']['s']) if ok else None
    out['reading'] = ('S0: no combination passes; stop P2 (no switch to another world)' if not ok
                      else f"primary {out['primary']}; go to stage 1 planning")
    json.dump(out, open(SUMM, 'w'), indent=1); print(json.dumps({k: (v['G_frac'], v['passes']) for k, v in out['combos'].items()}, indent=1)); print(out['reading'])


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if '--test' in sys.argv:
        sys.exit(0 if run_tests() else 1)
    if '--run' in sys.argv:
        run_all()
    if '--summarize' in sys.argv:
        summarize()
