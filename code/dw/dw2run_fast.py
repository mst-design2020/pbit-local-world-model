"""DW1 stage 2 runner (8x8 / 16x16, no exact filter). Plan: PLAN_DW1_stage2_v4.md.

usage: python dw2run.py N J snr rho inst out.json [methods=all] [T=1000]
Methods: beliefs FF, FFmf, WG16, WG1, WG64, CG1, WGg16 (forgetting control), WGind16 (TS only),
PFX<R> (rho>0); suffix 'g' = greedy (shortest path on posterior-mean costs), otherwise TS.
Later additions: WGt (temperature, Q1), WGm, HY*, and the EX1 arms WGd, WGw, WGl, WGs, WGc, WGe (plan
plans/dw/PLAN_EX1_v7.md; environment DW_WIN, DW_SHADOW, DW_ISCALE, DW_EPS).
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dw1core import (make_grid, dijkstra_path, obs_field, SNR, make_world, predict_field_refresh, gibbs_k2,
                     nb_seed)
from pfx import PFX
from fastchain import wg_day
from ex2rule import ex2_decide, ex2_observe, ex2_record
from t2est import make_t2, t2_gamma, t2_decide, t2_observe, t2_record
from hyfield import HyPredictor, _logit, _sig

HERE = os.path.dirname(os.path.abspath(__file__))
H_PRIOR = json.load(open(os.path.join(HERE, '..', 'ts', 'h_prior.json')))
Q_DIR = os.path.join(HERE, '..', '..', 'results', 'dw', 'prior_q')
CHAIN_KINDS = ('WGT', 'WGD', 'WG', 'WGd', 'WGl', 'WGw', 'WGs', 'WGc', 'WGe', 'WGt', 'WGm', 'WGg', 'WGind', 'CG', 'HY', 'HYmf', 'HYind', 'HYmfind')
LMULT = float(os.environ.get('DW2_LMULT', '3'))   # PFX window = LMULT/rho days (chosen on the selection half)
ALL_TS = ['FF', 'FFmf', 'WG16', 'WG1', 'CG1', 'WGg16', 'WGind16', 'PFX256']
ALL_METHODS = ALL_TS + [m + 'g' for m in ALL_TS if m != 'WGind16']


def adjacency(g):
    E, ptr, idx = g['E'], g['ptr'], g['idx']
    A = np.zeros((E, E))
    for e in range(E):
        A[e, idx[ptr[e]:ptr[e + 1]]] = 1.0
    return A


def prior_marginals(n, J, h, g, sweeps=20000, burn=2000, se_tol=0.005, batch=8, max_chains=256):
    """Per-edge prior marginals by independent Rao-Blackwellised Gibbs chains (cached).
    Chains are added in batches until the largest per-edge standard error (between-chain sd / sqrt(chains))
    is below se_tol. Also records the largest deviation between edges related by a grid symmetry."""
    os.makedirs(Q_DIR, exist_ok=True)
    f = os.path.join(Q_DIR, 'q_%d_%g.json' % (n, J))
    if os.path.exists(f):
        d = json.load(open(f))
        if 'se_max' in d:
            return np.array(d['q'])
    E = g['E']; A = adjacency(g)
    rs = np.random.RandomState(12345)
    est = []
    while True:
        for _ in range(batch):
            nb_seed(int(rs.randint(2 ** 31 - 1)))
            x = (rs.random_sample(E) < 0.3).astype(np.int8)
            H = np.full(E, h)
            ops = np.zeros(5, np.int64)
            acc = np.zeros(E)
            for it in range(burn + sweeps):
                gibbs_k2(x, H, J, g['ptr'], g['idx'], g['order'], 1, ops)
                if it >= burn:
                    acc += 1.0 / (1.0 + np.exp(-(H + J * (A @ x))))
            est.append(acc / sweeps)
        M = np.array(est)
        se = M.std(0, ddof=1) / np.sqrt(len(M))
        if se.max() < se_tol or len(M) >= max_chains:
            break
    q = M.mean(0)
    # symmetry check: edges with the same (orientation-free) distance profile to the grid boundary
    sym = None
    if 'edges' in g:
        key = {}
        for e, (u, v) in enumerate(g['edges']):
            pts = sorted([(min(c // n, n - 1 - c // n), min(c % n, n - 1 - c % n)) for c in (u, v)])
            k = tuple(sorted([tuple(sorted(p)) for p in pts]))
            key.setdefault(k, []).append(e)
        sym = float(max((q[v].max() - q[v].min()) for v in key.values()))
    json.dump(dict(q=q.tolist(), se_max=float(se.max()), chains=len(M), sweeps=sweeps, burn=burn, sym_dev=sym),
              open(f, 'w'))
    return q


class FF2:
    """Vectorised factored filter (same equations as dw1core.FactoredFilter; RK4, 8 steps/day)."""

    def __init__(self, g, h, J, q0, meanfield=False, nsteps=8):
        """h: scalar prior field, or a per-edge vector (calibrated FF)."""
        E, ptr, idx = g['E'], g['ptr'], g['idx']
        hv = np.full(E, float(h)) if np.ndim(h) == 0 else np.asarray(h, float)
        self.E, self.h, self.J, self.meanfield, self.nsteps = E, hv, J, meanfield, nsteps
        deg = np.diff(ptr)
        self.groups = []
        for d in np.unique(deg):
            es = np.nonzero(deg == d)[0]
            nbr = np.array([idx[ptr[e]:ptr[e + 1]] for e in es])
            cfg = ((np.arange(2 ** d)[:, None] >> np.arange(d)) & 1).astype(np.float64)
            sig = 1.0 / (1.0 + np.exp(-(hv[es][:, None] + J * cfg.sum(1)[None, :])))   # (n_e, 2^d)
            self.groups.append((es, nbr, cfg, sig))
        self.p = q0.copy()
        self.ops = np.zeros(5, np.int64)

    def phi(self, p):
        out = np.empty(self.E)
        for es, nbr, cfg, sig in self.groups:
            pn = p[nbr]                                   # (n_e, d)
            if self.meanfield:
                out[es] = 1.0 / (1.0 + np.exp(-(self.h[es] + self.J * pn.sum(1))))
                self.ops[0] += pn.size; self.ops[3] += len(es)
            else:
                w = np.prod(np.where(cfg[None, :, :] > 0, pn[:, None, :], 1 - pn[:, None, :]), axis=2)
                out[es] = (w * sig).sum(1)
                self.ops[0] += len(es) * cfg.shape[0] * (cfg.shape[1] + 1)
        return out

    def predict(self, rho):
        if rho == 0.0:
            return
        dt = 1.0 / self.nsteps
        p = self.p
        for _ in range(self.nsteps):
            k1 = rho * (self.phi(p) - p)
            k2 = rho * (self.phi(p + 0.5 * dt * k1) - (p + 0.5 * dt * k1))
            k3 = rho * (self.phi(p + 0.5 * dt * k2) - (p + 0.5 * dt * k2))
            k4 = rho * (self.phi(p + dt * k3) - (p + dt * k3))
            p = p + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            self.ops[0] += 4 * self.E * 3
        self.p = np.clip(p, 1e-12, 1 - 1e-12)

    def update(self, on, dH):
        l = np.exp(np.clip(dH, -700, 700))
        pe = self.p[on]
        self.p[on] = l * pe / (1 - pe + l * pe)
        self.ops[3] += len(on); self.ops[0] += 3 * len(on)


def calibrated_h(g, J, q, meanfield=False):
    """Per-edge fields with phi_e(q; h_e) = q_e: the factored closure is then stationary at the Ising
    prior marginals (bisection; phi_e increases with h_e)."""
    lo = np.full(g['E'], -30.0); hi = np.full(g['E'], 30.0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        f = FF2(g, mid, J, q, meanfield=meanfield).phi(q)
        up = f > q
        hi = np.where(up, mid, hi); lo = np.where(up, lo, mid)
    return 0.5 * (lo + hi)


def split_name(m):
    greedy = m.endswith('g')
    base = m[:-1] if greedy else m
    for pre in ('HYmfind', 'HYmf', 'HYind', 'HY', 'WGT', 'WGD', 'WGm', 'WGind', 'WGg', 'WGt', 'WGd', 'WGl', 'WGw', 'WGs', 'WGc', 'WGe', 'WG', 'CG', 'PFX', 'FFmfcal', 'FFcal', 'FFmf', 'FF'):
        if base.startswith(pre):
            rest = base[len(pre):]
            return pre, (int(rest) if rest else None), greedy
    raise ValueError(m)


def run(n, J, snr, rho, inst, methods, T):
    g = make_grid(n)
    E, V = g['E'], n * n
    ptr, idx, order = g['ptr'], g['idx'], g['order']
    A = adjacency(g)
    h = float(H_PRIOR['%d_%g' % (n, J)])
    q = prior_marginals(n, J, h, g)
    t0 = np.random.RandomState(10_000 + inst).uniform(1.0, 2.0, E)
    a, s = SNR[snr]
    # initial true state: long Gibbs run of the prior from a seeded start
    nb_seed(int(np.random.RandomState([5, inst]).randint(2 ** 31 - 1)))
    x0 = (np.random.RandomState([6, inst]).random_sample(E) < q).astype(np.int8)
    gibbs_k2(x0, np.full(E, h), J, ptr, idx, order, 1000, np.zeros(5, np.int64))
    rsw = np.random.RandomState([1, inst])
    xs, nflip = make_world(g, h, J, rho, T, x0, rsw)
    noise = np.random.RandomState([2, inst]).normal(0, s, (T, E))        # keyed by (day, edge)
    aptr, anode, aedge, src, dst = g['aptr'], g['anode'], g['aedge'], g['src'], g['dst']

    def path(w):
        return dijkstra_path(w, aptr, anode, aedge, src, dst, V)

    mus = t0[None, :] * (1.0 + a * xs)
    optc = np.array([float(mus[t] @ path(mus[t])) for t in range(T)])
    rho_hat = float(os.environ['DW_RHO_HAT']) if os.environ.get('DW_RHO_HAT') else rho   # T1: belief's rate (default: true rho)
    gam = float(np.exp(-rho_hat))
    out = dict(n=n, J=J, snr=snr, rho=rho, rho_hat=rho_hat, inst=inst, T=T, h=h, E=E, nflip=int(nflip), stage='2', methods={})
    for m in methods:
        kind, k, greedy = split_name(m)
        if kind == 'PFX' and rho == 0:
            continue
        regret = np.zeros(T); brier = np.zeros(T); logl = np.zeros(T); ent = np.zeros(T)
        masks = np.zeros((T, E), np.int8)
        ops = np.zeros(5, np.int64)
        st = {}
        nobs = 0
        t1 = time.time()
        for t in range(T):
            rng = np.random.RandomState([3, inst, t])
            nb_seed(int(np.random.RandomState([4, inst, t]).randint(2 ** 31 - 1)))
            if kind in ('FF', 'FFmf', 'FFcal', 'FFmfcal'):
                if t == 0:
                    mf = kind in ('FFmf', 'FFmfcal')
                    hh = calibrated_h(g, J, q, mf) if kind.endswith('cal') else h
                    st['ff'] = FF2(g, hh, J, q, meanfield=mf)
                else:
                    st['ff'].predict(rho)
                mhat = st['ff'].p.copy()
                xsmp = (rng.random_sample(E) < mhat).astype(np.int8)
                ops[1] += E
            elif kind in CHAIN_KINDS:
                if t == 0:
                    st['D'] = np.zeros(E)
                    st['x'] = (rng.random_sample(E) < q).astype(np.int8)
                    ops[1] += E
                    if kind == 'WGT':
                        st['t2'] = make_t2(q, t0, a, s, rho)
                    if kind.startswith('HY'):
                        st['hp'] = HyPredictor(lambda m0, mf: FF2(g, h, J, m0, meanfield=mf), q, J, A, rho)
                        st['hpkind'] = 'LRmf' if kind.startswith('HYmf') else 'LR'
                        st['mpost'] = q.copy()
                else:
                    if kind.startswith('HY'):
                        st['D'] = st['hp'].predict(st['hpkind'], st['D'], st['mpost'])
                    elif kind == 'WGg':
                        st['D'] = gam * st['D']; ops[3] += E
                    elif kind == 'WGT':                 # T2a: the day's rate from the estimator (or the true rate)
                        st['D'] = predict_field_refresh(st['D'], q, t2_gamma(st['t2'], t, inst))
                        ops[3] += 3 * E; ops[0] += 4 * E
                    else:
                        st['D'] = predict_field_refresh(st['D'], q, gam)
                        ops[3] += 3 * E; ops[0] += 4 * E
                    if kind == 'CG':
                        st['x'] = (rng.random_sample(E) < q).astype(np.int8)
                        ops[1] += E
                # WGt: tempered WG, field and coupling multiplied by tau (env DW_TAU, chosen on the selection half)
                tau = float(os.environ['DW_TAU']) if kind == 'WGt' else 1.0
                Hf = tau * (h + st['D']); Jt = tau * J
                rb = np.zeros(E)
                keep = kind in ('WGl', 'WGw', 'WGs', 'WGc', 'WGe', 'WGD', 'WGT')
                if keep:
                    W = int(os.environ['DW_WIN']) if kind not in ('WGD', 'WGT') else k; P = np.empty((k, E))
                rb = wg_day(st['x'], Hf, Jt, ptr, idx, order, k, ops, P if keep else np.empty((1, 1)), keep)
                mhat = rb / k
                # EX1 (plan v7). The belief, its chain and its k sweeps are those of WG-k; only the estimate used
                # for the greedy decision differs (prediction scores always use the k-sweep mean). B = means of the
                # k/W consecutive blocks of W sweeps; block draws use RandomState([7, inst, t]), separate from the
                # chain's random numbers and the same for every arm:
                #  WGw: one block drawn at random, the same block for all edges (the sampler's own error at window
                #       W, correlated between edges);
                #  WGl: the last block (carries the chain's day-to-day persistence);
                #  WGs: each edge takes the W-sweep block mean of an independently chosen block of the same day's
                #       chain (same per-edge error distribution as WGw, correlation between edges removed);
                #  WGc: as WGs, deviations from the k-sweep mean multiplied by DW_ISCALE (fixed on the selection set
                #       so that the rate of days whose path differs from the k-sweep path matches WGw);
                #  WGe: k-sweep mean; with probability DW_EPS (fixed on the selection set) the shortest path on
                #       costs whose congestion probabilities are replaced by uniform random numbers in [0, 1].
                #  WGd: WG-k greedy plus a shadow chain (a copy of the state after the k sweeps, DW_SHADOW sweeps)
                #       to record the error of the k-sweep mean against a long run; decisions unchanged.
                mhat_dec = None
                if kind == 'WGD':
                    mhat_dec = ex2_decide(st, t, inst, k, P, mhat, path, t0, a)
                elif kind == 'WGT':
                    mhat_dec = t2_decide(st['t2'], t, inst, k, P, mhat)
                elif keep:
                    mfull = mhat
                    rs7 = np.random.RandomState([7, inst, t])
                    B = P[: (k // W) * W].reshape(k // W, W, E).mean(1)
                    if kind == 'WGw':
                        mhat_dec = B[rs7.randint(k // W)]
                    elif kind == 'WGl':                 # last block: carries the chain's day-to-day persistence
                        mhat_dec = P[k - W:].mean(0)
                    elif kind in ('WGs', 'WGc'):
                        pick = B[rs7.randint(k // W, size=E), np.arange(E)]
                        c = float(os.environ['DW_ISCALE']) if kind == 'WGc' else 1.0
                        raw = mfull + c * (pick - mfull)
                        st['nclip'] = st.get('nclip', 0) + int(np.count_nonzero((raw < 0) | (raw > 1)))
                        mhat_dec = np.clip(raw, 0.0, 1.0)
                    else:
                        mhat_dec = mfull
                        if rs7.random_sample() < float(os.environ['DW_EPS']):
                            st['erand'] = st.get('erand', 0) + 1
                            mhat_dec = rs7.random_sample(E)
                    st.setdefault('err', []).append(mhat_dec - mfull)
                    if greedy:
                        pf = path(t0 * (1.0 + a * mfull)); pd = path(t0 * (1.0 + a * mhat_dec))
                        st['ndiff'] = st.get('ndiff', 0) + int(np.any(pf != pd))
                if kind == 'WGd':
                    xs2 = st['x'].copy(); r2 = np.zeros(E); K2 = int(os.environ['DW_SHADOW'])
                    for j in range(K2):
                        gibbs_k2(xs2, Hf, Jt, ptr, idx, order, 1, np.zeros(5, np.int64))
                        r2 += 1.0 / (1.0 + np.exp(-np.clip(Hf + Jt * (A @ xs2), -500, 500)))
                    st.setdefault('err', []).append(mhat - r2 / K2)
                if kind in ('WGind', 'HYind', 'HYmfind'):
                    xsmp = (rng.random_sample(E) < mhat).astype(np.int8)
                else:
                    xsmp = st['x'].copy()
            elif kind == 'PFX':
                if t == 0:
                    X0 = np.empty((k, E), np.int8)
                    for r in range(k):
                        xr = (rng.random_sample(E) < q).astype(np.int8)
                        gibbs_k2(xr, np.full(E, h), J, ptr, idx, order, 200, ops)
                        X0[r] = xr
                    st['pf'] = PFX(k, int(np.ceil(LMULT / rho)), 1, rho, h, J, g, X0)
                else:
                    st['pf'].predict()
                X = st['pf'].states()
                mhat = X.mean(0)
                xsmp = X[rng.randint(k)].copy()
            else:
                raise ValueError(m)
            dec = mhat_dec if kind in ('WGl', 'WGw', 'WGs', 'WGc', 'WGe', 'WGD', 'WGT') else None
            w = t0 * (1.0 + a * ((mhat if dec is None else dec) if greedy else xsmp))
            mask = path(w)
            masks[t] = mask
            regret[t] = float(mus[t] @ mask) - optc[t]
            pc = np.clip(mhat, 1e-6, 1 - 1e-6)
            brier[t] = float(((mhat - xs[t]) ** 2).mean())
            logl[t] = float(-(xs[t] * np.log(pc) + (1 - xs[t]) * np.log(1 - pc)).mean())
            ent[t] = float(-(pc * np.log(pc) + (1 - pc) * np.log(1 - pc)).mean())
            on = np.nonzero(mask)[0]
            nobs += len(on)
            y = mus[t, on] + noise[t, on]
            dH = obs_field(y, t0[on], a, s)
            if kind in ('FF', 'FFmf', 'FFcal', 'FFmfcal'):
                st['ff'].update(on, dH)
            elif kind in CHAIN_KINDS:
                if kind == 'WGD':
                    ex2_observe(st, on, y, mhat, mask, t0, a, s)
                if kind == 'WGT':
                    te = time.time(); t2_observe(st['t2'], t, on, y, mhat, xs[t], E); st['t2sec'] = st.get('t2sec', 0.0) + time.time() - te
                st['D'] = st['D'].copy(); st['D'][on] += dH; ops[0] += len(on)
                if kind.startswith('HY'):           # posterior marginals: RB marginals, observed edges updated
                    mp = mhat.copy(); mp[on] = _sig(_logit(mhat[on]) + dH); st['mpost'] = mp
                    ops[0] += 3 * len(on)
            elif kind == 'PFX':
                st['pf'].update(on, dH, rng)
        if kind in ('FF', 'FFmf', 'FFcal', 'FFmfcal'):
            ops = st['ff'].ops + ops
        if kind.startswith('HY'):
            ops = st['hp'].ops + ops
        if kind == 'PFX':
            ops = st['pf'].ops + ops
        rec = dict(Rmean=float(regret.mean()), R2=float(regret[T // 2:].mean()), brier=float(brier.mean()),
                   logloss=float(logl.mean()), entropy=float(ent.mean()),
                   switch=float(np.mean(np.any(masks[1:] != masks[:-1], axis=1))),
                   uniq_obs=int(np.count_nonzero(masks.any(0))),
                   obs_per_refresh=float(nobs / (rho * E * T)) if rho > 0 else None,
                   ops=[int(v) for v in ops], sec=time.time() - t1)
        if kind in ('WGl', 'WGw', 'WGs', 'WGc', 'WGe'):
            rec['diff_rate'] = st.get('ndiff', 0) / T; rec['erand_rate'] = st.get('erand', 0) / T
        if kind in ('WGd', 'WGl', 'WGw', 'WGs', 'WGc', 'WGe'):
            rec['env'] = {v: os.environ.get(v) for v in ('DW_WIN', 'DW_SHADOW', 'DW_ISCALE', 'DW_EPS')}
        if kind == 'WGc':
            rec['clip_frac'] = st.get('nclip', 0) / (T * E)
        if kind in ('WGd', 'WGl', 'WGw', 'WGs', 'WGc'):
            # error of the decision estimate against the long-run mean: size, bias, day-to-day autocorrelation,
            # correlation between neighbouring edges (pooled over days and neighbour pairs)
            Er = np.array(st['err']); rec['err_abs'] = float(np.abs(Er).mean()); rec['err_bias'] = float(Er.mean())
            rec['err_rms'] = float(np.sqrt((Er ** 2).mean()))
            rec['err_edge_bias'] = float(np.sqrt((Er.mean(0) ** 2).mean()))   # size of each edge's time-mean error
            hT = len(Er) // 2                                                  # same, first / second half (exploratory)
            rec['err_edge_bias_h1'] = float(np.sqrt((Er[:hT].mean(0) ** 2).mean())); rec['err_edge_bias_h2'] = float(np.sqrt((Er[hT:].mean(0) ** 2).mean()))
            rec['err_ac1'] = float(np.mean([np.corrcoef(Er[1:, e], Er[:-1, e])[0, 1] for e in range(E) if Er[:, e].std() > 0]))
            ii, jj = np.nonzero(np.triu(A))
            rec['err_nbcorr'] = float(np.corrcoef(Er[:, ii].ravel(), Er[:, jj].ravel())[0, 1])
        if kind == 'WGD':
            rec['ex2'] = ex2_record(st)
        if kind == 'WGT':
            rec['t2'] = t2_record(st['t2']); rec['t2']['est_sec'] = st.get('t2sec', 0.0)
        if kind == 'PFX':
            rec['ess'] = float(np.mean(st['pf'].ess)); rec['C'] = st['pf'].C; rec['L'] = st['pf'].L
            rec.update(st['pf'].summary())
        out['methods'][m] = rec
    return out


def main():
    n, J, snr, rho, inst = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
    outp = sys.argv[6]
    methods = ALL_METHODS if len(sys.argv) <= 7 or sys.argv[7] == 'all' else sys.argv[7].split(',')
    T = int(sys.argv[8]) if len(sys.argv) > 8 else 1000
    json.dump(run(n, J, snr, rho, inst, methods, T), open(outp, 'w'))


if __name__ == '__main__':
    main()
