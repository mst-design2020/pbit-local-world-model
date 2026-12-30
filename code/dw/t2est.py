"""T2a (plan plans/dw/t2/PLAN_T2a_v1.md, v1.3.1): online estimate of the world's rate rho from the agent's own noisy
observations, and the T2 arm 'WGT' (WG-k chain, greedy, decision block b per day).

Estimator (plan section 2). For every edge e, a two-state HMM with the belief's own approximation: between two
observations Delta days apart the edge keeps its state with probability gamma^Delta (gamma = exp(-rho)), otherwise it
is redrawn from its prior marginal q_e; before its first observation the edge has distribution q_e; emissions are
y ~ N(t0_e (1 + a x), s). The forward log-likelihood of every edge is summed for each point of a log-rho grid; the
posterior over the grid is proportional to exp(L / kappa) (log-uniform prior). Nothing here is hard-coded: grid,
kappa candidates, calibration, table and b* come from environment variables / results/dw/ex2/frozen.json.

Environment (all read in make_t2):
  DW_T2_PRED   true | est | sample          rate used by the prediction step (gamma)
  DW_T2_B      bstar | tab_true | tab_est | tab_sample | itab_est    how the decision block b is set
  DW_T2_PRED_K multiplier k on the true rate for PRED=true (stage 0b), default 1
  DW_T2_TAB_K  multiplier k on the true rate for B=tab_true (stage 0b), default 1
  DW_T2_KAPPAS comma list of kappa candidates recorded (default 1,2,4,8,16,32)
  DW_T2_KAPPA  kappa used by the arm (default 1)
  DW_T2_CAL    'c0:c1' (or 'c0,c1') relabelling log rho -> c0 + c1 log rho of the posterior grid (default none)
  DW_T2_GRIDK  number of grid points (default 49); DW_T2_WIDEN decades added on each side (default 1)
"""
import os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.path.join(HERE, '..', '..', 'results', 'dw', 'ex2', 'frozen.json')


def load_frozen():
    fz = json.load(open(FROZEN))
    tab = {float(r): int(b) for r, b in fz['table'].items()}
    return fz, np.array(sorted(tab)), np.array([tab[r] for r in sorted(tab)]), int(fz['bstar']), int(fz['DW_WARM'])


def table_b(rho, tr, tb):
    """Table lookup: boundaries at geometric means of neighbouring table points; at or below a boundary -> lower point;
    outside the table range -> end point."""
    lr = np.log(rho)
    bnd = 0.5 * (np.log(tr[:-1]) + np.log(tr[1:]))
    i = int(np.searchsorted(bnd + 1e-9, lr, side='left'))   # lr within 1e-9 of a boundary counts as on it -> lower
    return int(tb[i])


def itable_b(rho, tr, tb):
    """Interpolated table (descriptive): log b linear in log rho, rounded to the nearest power of two in log2 (exact
    middle -> smaller), outside the table range -> end point."""
    lr = float(np.clip(np.log(rho), np.log(tr[0]), np.log(tr[-1])))
    lb = float(np.interp(lr, np.log(tr), np.log2(tb)))
    f = np.floor(lb)
    return int(2 ** (f if lb - f <= 0.5 else f + 1))


class RhoEstimator:
    def __init__(self, q, t0, a, s, rlo, rhi, K, kappas, kappa, cal):
        self.q = q.copy(); self.t0 = t0; self.a = a; self.s = s
        self.lr = np.linspace(np.log(rlo), np.log(rhi), K)        # log rho grid (log-uniform prior)
        self.rg = np.exp(self.lr)
        self.kappas = list(kappas); self.kappa = float(kappa)
        self.cal = cal
        E = q.shape[0]
        self.alpha = np.tile(q[:, None], (1, K))                    # filtered P(x=1) at last observation, per grid pt
        self.last = np.full(E, -1, np.int64)                       # day of last observation (-1: never)
        self.L = np.zeros(K)
        self.nobs = np.zeros(E, np.int64)

    def update(self, t, on, y):
        if len(on) == 0:
            return
        q = self.q[on][:, None]
        al = self.alpha[on]
        d = (t - self.last[on]).astype(float)
        never = self.last[on] < 0
        g = np.exp(-np.outer(d, self.rg))                           # gamma^Delta
        p = np.where(never[:, None], q, g * al + (1 - g) * q)
        lo, hi = self.t0[on], self.t0[on] * (1.0 + self.a)
        f0 = np.exp(-0.5 * ((y - lo) / self.s) ** 2)[:, None]
        f1 = np.exp(-0.5 * ((y - hi) / self.s) ** 2)[:, None]
        lik = p * f1 + (1 - p) * f0
        lik = np.maximum(lik, 1e-300)
        self.L += np.log(lik).sum(0)                                # constant factors cancel in the posterior
        self.alpha[on] = p * f1 / lik
        self.last[on] = t
        self.nobs[on] += 1

    def weights(self, kappa=None):
        z = self.L / (self.kappa if kappa is None else kappa)
        w = np.exp(z - z.max())
        return w / w.sum()

    def labels(self):
        """log rho labels of the grid after calibration (weights unchanged)."""
        if self.cal is None:
            return self.lr
        return self.cal[0] + self.cal[1] * self.lr

    @staticmethod
    def quant_idx(w, p):
        return int(np.searchsorted(np.cumsum(w), p - 1e-12, side='left'))

    def summary(self, kappa=None):
        w = self.weights(kappa)
        return self.quant_idx(w, 0.5), self.quant_idx(w, 0.05), self.quant_idx(w, 0.95)

    def median_rho(self):
        return float(np.exp(self.labels()[self.summary()[0]]))

    def mean_gamma(self):
        return float(self.weights() @ np.exp(-np.exp(self.labels())))

    def sample_rho(self, rs):
        return float(np.exp(self.labels()[rs.choice(len(self.lr), p=self.weights())]))


def make_t2(q, t0, a, s, rho):
    fz, tr, tb, bstar, warm = load_frozen()
    pred = os.environ['DW_T2_PRED']; bmode = os.environ['DW_T2_B']
    if pred not in ('true', 'est', 'sample') or bmode not in ('bstar', 'tab_true', 'tab_est', 'tab_sample', 'itab_est'):
        raise ValueError((pred, bmode))
    if (pred == 'sample') != (bmode == 'tab_sample'):
        raise ValueError('sample prediction goes with tab_sample')
    widen = float(os.environ.get('DW_T2_WIDEN', '1'))
    K = int(os.environ.get('DW_T2_GRIDK', '49'))
    kappas = [float(v) for v in os.environ.get('DW_T2_KAPPAS', '1,2,4,8,16,32').split(',')]
    kappa = float(os.environ.get('DW_T2_KAPPA', '1'))
    cal = os.environ.get('DW_T2_CAL', 'none')
    cal = None if cal == 'none' else tuple(float(v) for v in cal.replace(':', ',').split(','))   # ':' form survives the job runner's comma split
    if cal is not None and not cal[1] > 0:
        raise ValueError('calibration slope must be positive')
    est = RhoEstimator(q, t0, a, s, tr[0] / 10 ** widen, tr[-1] * 10 ** widen, K, kappas, kappa, cal)
    return dict(est=est, pred=pred, b=bmode, tr=tr, tb=tb, bstar=bstar, warm=warm, rho=rho,
                kpred=float(os.environ.get('DW_T2_PRED_K', '1')), ktab=float(os.environ.get('DW_T2_TAB_K', '1')),
                rec=dict(b=[], med=[], gam=[], rs=[], obsfrac=[], kq={str(k): [] for k in kappas}),
                dsum=np.zeros((2, q.shape[0])), dcnt=np.zeros((2, q.shape[0]), np.int64), prevon=None)


def t2_gamma(T2, t, inst):
    """Rate for the prediction step into day t (t >= 1), from the posterior after day t-1's observations. For
    'sample' the day's draw (RandomState([11, inst, t])) is also used for the table that day."""
    if T2['pred'] == 'true':
        return float(np.exp(-T2['kpred'] * T2['rho']))
    if T2['pred'] == 'est':
        return T2['est'].mean_gamma()
    r = T2['est'].sample_rho(np.random.RandomState([11, inst, t]))
    T2['srho'] = r
    return float(np.exp(-r))


def t2_block(T2, t, inst):
    m = T2['b']
    if m in ('tab_est', 'itab_est', 'tab_sample') and t < T2['warm']:   # estimator-driven b waits DW_WARM days
        return T2['bstar']
    if m == 'bstar':
        return T2['bstar']
    if m == 'tab_true':
        return table_b(T2['ktab'] * T2['rho'], T2['tr'], T2['tb'])
    if m == 'tab_est':
        return table_b(T2['est'].median_rho(), T2['tr'], T2['tb'])
    if m == 'itab_est':
        return itable_b(T2['est'].median_rho(), T2['tr'], T2['tb'])
    return table_b(T2['srho'], T2['tr'], T2['tb'])                # the day's draw, made in t2_gamma


def t2_decide(T2, t, inst, k, P, mfull):
    b = t2_block(T2, t, inst)
    T2['rec']['b'].append(int(b))
    if b >= k:
        return mfull
    rs7 = np.random.RandomState([7, inst, t])
    j = rs7.randint(k // b)
    return P[j * b:(j + 1) * b].mean(0)


def t2_observe(T2, t, on, y, mhat, xs_t, E):
    """After day t's decision: score yesterday-observed vs not-observed edges (next-day log loss minus prior-only
    log loss, per edge), then add today's observations to the estimator and record its summaries."""
    est = T2['est']
    pc = np.clip(mhat, 1e-6, 1 - 1e-6); qc = np.clip(est.q, 1e-6, 1 - 1e-6)
    ll = -(xs_t * np.log(pc) + (1 - xs_t) * np.log(1 - pc))
    l0 = -(xs_t * np.log(qc) + (1 - xs_t) * np.log(1 - qc))
    if T2['prevon'] is not None:
        obs = np.zeros(E, bool); obs[T2['prevon']] = True
        for gi, msk in ((0, obs), (1, ~obs)):
            T2['dsum'][gi, msk] += (ll - l0)[msk]; T2['dcnt'][gi, msk] += 1
    T2['prevon'] = on.copy()
    est.update(t, on, y)
    r = T2['rec']
    r['obsfrac'].append(len(on) / E)
    r['med'].append(est.median_rho()); r['gam'].append(est.mean_gamma())
    if T2['pred'] == 'sample':
        r['rs'].append(T2.get('srho'))
    for kk in est.kappas:
        r['kq'][str(kk)].append(list(est.summary(kk)))


def t2_record(T2):
    est = T2['est']
    keys = ('DW_T2_PRED', 'DW_T2_B', 'DW_T2_PRED_K', 'DW_T2_TAB_K', 'DW_T2_KAPPAS', 'DW_T2_KAPPA', 'DW_T2_CAL',
            'DW_T2_GRIDK', 'DW_T2_WIDEN')
    r = T2['rec']
    return dict(env={v: os.environ.get(v) for v in keys}, grid_lr=[float(v) for v in est.lr],
                b=r['b'], med=r['med'], gam=r['gam'], srho=r['rs'], obsfrac=r['obsfrac'], kq=r['kq'],
                nobs=[int(v) for v in est.nobs], qdiff=[float(v) for v in np.minimum(est.q, 1 - est.q)],
                dsum=T2['dsum'].tolist(), dcnt=T2['dcnt'].tolist(), bstar=T2['bstar'], warm=T2['warm'])
