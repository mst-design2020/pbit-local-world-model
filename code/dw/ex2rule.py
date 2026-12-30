"""EX2 (plan v9): the decision block length b_t is set each day from a cue computed from quantities the agent can see.

Settings come from environment variables, fixed on the selection seeds (nothing is hard-coded here):
  DW_CUE   A | B | C | D        cue (A route switching, B staleness, C surprise, D performance drop)
  DW_H     EWMA half-life in days (A, C, D; the long EWMA of D uses min(10*h, DW_HLONG_CAP))
  DW_HLONG_CAP                   cap of the long half-life of D in days
  DW_M, DW_S                     log2 b_t = clip(DW_M + DW_S * z_t, 0, log2 k), rounded to an integer power of two
  DW_MU, DW_SD                   frozen standardisation of the cue (z_t = (cue - DW_MU) / DW_SD)
  DW_BSTAR, DW_WARM              b_t = DW_BSTAR on days t < DW_WARM
Cues use information up to the decision on day t:
  A  EWMA of 1{route chosen on the k-sweep mean (before the decision) differs from yesterday's}
  B  mean, over the edges not observed on the last day, of the days since each was last observed (edges never
     observed count from day 0, so the cue drifts upward while such edges remain)
  C  EWMA of the mean predictive negative log-likelihood of the observed noisy costs (mixture of the two cost
     levels weighted by the k-sweep mean), updated after each day's observations
  D  short EWMA minus long EWMA of (observed path cost / predicted path cost on the k-sweep mean)
Decision: b = k uses the k-sweep mean itself (no extra random numbers, identical to WG-k); b < k uses one block of b
consecutive sweeps drawn with RandomState([7, inst, t]) (identical to WGw with DW_WIN = b)."""
import os
import numpy as np


def _env(name):
    return float(os.environ[name])


def _alpha(h):
    return 1.0 - 2.0 ** (-1.0 / h)


def bob_init(st, E, k, T):
    """Bandit-over-Bandits (Cheung, Simchi-Levi & Zhu 2019): EXP3 over the decision block lengths b = 1, 2, ..., k,
    one choice per block of H = round(sqrt(T)) days, reward = 1 - (observed path cost / path cost if every edge on
    the path were congested), averaged over the block and clipped to [0, 1]. EXP3 rate as in Auer et al. (2002),
    gamma = min(1, sqrt(K ln K / ((e - 1) n))) with n = number of blocks. Draws use RandomState([8, inst, block])."""
    K = int(round(np.log2(k))) + 1
    H = int(round(np.sqrt(T))); n = -(-T // H)
    st['ex2'] = dict(cue='BOB', K=K, H=H, gam=min(1.0, np.sqrt(K * np.log(K) / ((np.e - 1) * n))), w=np.ones(K),
                     arm=None, p=None, rsum=0.0, rn=0, b=[], c=[], nsw=0, age=np.zeros(E))


def bob_decide(st, t, inst, k, P, mfull):
    e = st['ex2']
    if t % e['H'] == 0:
        if e['arm'] is not None and e['rn'] > 0:             # close the previous block: importance-weighted update
            xhat = (e['rsum'] / e['rn']) / e['p'][e['arm']]
            e['w'][e['arm']] *= np.exp(e['gam'] * xhat / e['K'])
            e['w'] /= e['w'].max()
        e['p'] = (1 - e['gam']) * e['w'] / e['w'].sum() + e['gam'] / e['K']
        e['arm'] = int(np.random.RandomState([8, inst, t // e['H']]).choice(e['K'], p=e['p']))
        e['rsum'] = 0.0; e['rn'] = 0
    b = 2 ** e['arm']
    e['b'].append(b); e['c'].append(float(e['p'][e['arm']]))
    if b >= k:
        return mfull
    rs7 = np.random.RandomState([7, inst, t])
    j = rs7.randint(k // b)
    return P[j * b:(j + 1) * b].mean(0)


def ex2_init(st, E, k):
    cue = os.environ['DW_CUE']
    st['ex2'] = dict(cue=cue, mu=_env('DW_MU'), sd=_env('DW_SD'), m=_env('DW_M'), s=_env('DW_S'),
                     bstar=int(os.environ['DW_BSTAR']), warm=int(os.environ['DW_WARM']), lk=int(round(np.log2(k))),
                     age=np.zeros(E), prev=None, b=[], c=[], nsw=0)
    e = st['ex2']
    if not e['sd'] > 0:
        raise ValueError('DW_SD must be positive')
    if cue in ('A', 'C', 'D'):
        e['al'] = _alpha(_env('DW_H'))
        e['ew'] = e['mu'] if cue != 'D' else 0.0
    if cue == 'D':
        hl = min(10.0 * _env('DW_H'), _env('DW_HLONG_CAP'))
        e['alL'] = _alpha(hl)
        e['ewS'] = 1.0 + e['mu']; e['ewL'] = 1.0   # ratio observed / predicted starts at 1; the difference starts at DW_MU


def ex2_decide(st, t, inst, k, P, mfull, path, t0, a):
    E = mfull.shape[0]
    if 'ex2' not in st:
        if os.environ['DW_CUE'] == 'BOB':
            bob_init(st, E, k, int(os.environ['DW_T']))
        else:
            ex2_init(st, E, k)
    if st['ex2']['cue'] == 'BOB':
        st['ex2']['pf'] = None
        return bob_decide(st, t, inst, k, P, mfull)
    e = st['ex2']
    pf = path(t0 * (1.0 + a * mfull))
    if e['cue'] == 'A' and e['prev'] is not None:
        e['ew'] = (1 - e['al']) * e['ew'] + e['al'] * float(np.any(pf != e['prev']))
    e['prev'] = pf
    if e['cue'] == 'A' or e['cue'] == 'C':
        c = e['ew']
    elif e['cue'] == 'B':
        un = e['age'] > 0                      # edges not observed on the last day
        c = float(e['age'][un].mean()) if un.any() else 0.0
    else:
        c = e['ewS'] - e['ewL']
    e['c'].append(c)
    if t < e['warm']:
        b = e['bstar']
    else:
        z = (c - e['mu']) / e['sd']
        lb = min(max(e['m'] + e['s'] * z, 0.0), float(e['lk']))
        b = 2 ** int(np.floor(lb + 0.5))
    e['b'].append(b)
    e['pf'] = pf
    if b >= k:
        return mfull
    rs7 = np.random.RandomState([7, inst, t])
    nb = k // b
    j = rs7.randint(nb)
    return P[j * b:(j + 1) * b].mean(0)


def ex2_observe(st, on, y, mhat, mask, t0, a, s):
    e = st['ex2']
    if e['cue'] == 'BOB':
        e['rsum'] += min(max(1.0 - float(y.sum() / (t0[on] * (1.0 + a)).sum()), 0.0), 1.0); e['rn'] += 1
        return
    e['age'] += 1.0
    e['age'][on] = 0.0
    if e['cue'] == 'C':
        lo, hi = t0[on], t0[on] * (1.0 + a)
        p = mhat[on]
        lik = (1 - p) * np.exp(-0.5 * ((y - lo) / s) ** 2) + p * np.exp(-0.5 * ((y - hi) / s) ** 2)
        nll = float(np.mean(-np.log(np.maximum(lik, 1e-300)) + np.log(s * np.sqrt(2 * np.pi))))
        e['ew'] = (1 - e['al']) * e['ew'] + e['al'] * nll
    elif e['cue'] == 'D':
        r = float(y.sum() / (t0[on] * (1.0 + a * mhat[on])).sum())
        e['ewS'] = (1 - e['al']) * e['ewS'] + e['al'] * r
        e['ewL'] = (1 - e['alL']) * e['ewL'] + e['alL'] * r
    if np.any(e['pf'] != mask):
        e['nsw'] += 1


def ex2_record(st):
    e = st['ex2']
    keys = ('DW_T', 'DW_CUE', 'DW_H', 'DW_HLONG_CAP', 'DW_M', 'DW_S', 'DW_MU', 'DW_SD', 'DW_BSTAR', 'DW_WARM')
    return dict(env={v: os.environ.get(v) for v in keys}, b=[int(v) for v in e['b']], cue=[float(v) for v in e['c']],
                diff_rate=e['nsw'] / max(len(e['b']), 1))
