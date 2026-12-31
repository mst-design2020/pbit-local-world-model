"""P4a part A (plan PLAN_P4a_v4_4.md sections 4-5): count uniformization attempts of the frozen P1d
configuration (C2, N=64, m=16, kappa=1, instant pulse delta=3 tau_obs, primary regime, landscapes 61-84).
The P1d run is repeated exactly; _gillespie is wrapped (same arguments, same RNG) to record, for every member
segment, Lambda (largest exit rate of the generator used) and the chain time T.  Attempts = Lambda x T.
Forward samples run the free generator from the latch over the next gap: attempts = Lambda_free x gap each.
Check: the R6m16 loss must equal the stored P1d value (results/phys/p1d_eval.json).
Also records the smallest/largest move probability q = Q_ij/Lambda needed (for the reported calibration).
-> results/phys/p4a_counts.json"""
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'code/phys')
import p1world as pw, p1c, p1d_eval as ev

ORIG = p1c._gillespie


def one(ls):
    rec = []          # (Lambda, T, kind) for each member segment
    qmin = [1.0]; qmax = [0.0]

    def wrapped(x, Q, T, o, Wwin, s):
        lam = float(-np.diag(Q).min())   # largest exit rate
        off = Q[~np.eye(Q.shape[0], dtype=bool)]
        off = off[off > 0] / lam
        if off.size:
            qmin[0] = min(qmin[0], float(off.min())); qmax[0] = max(qmax[0], float(off.max()))
        rec.append((lam, float(T)))
        return ORIG(x, Q, T, o, Wwin, s)

    p1c._gillespie = wrapped
    P = dict(pw.DEFAULTS); P['regimes'] = {'r': ev.REG['primary']}
    W = pw.World(ls, P); S = W.simulate(ev.NOBS, 'r', np.random.default_rng(1000 + ls))
    f = pw.run_filters(W, S, ev.lams); to = S['tau_obs']
    L = p1c.run_C(W, S, 64, 1.0, 1.0, 3 * to, ev.WIN * to, ev.lams, 5000 + ls, 'C2', extra=True, ms=ev.MS)
    p1c._gillespie = ORIG
    out = ev.dg(L, f)
    # free generator rate
    Qf = p1c.gen_from_energy(1.0 * W.F, 1.0 / W.M); lam_f = float(-np.diag(Qf).min())   # largest exit rate
    n = len(S['t']); N = 64
    # segments are recorded in call order: per observation k, first N free segments (gap before obs k,
    # absent if T==0 is never the case here), then N pulse segments.  Split by T: pulse T == 3*to exactly.
    arr = np.array(rec)
    # plan check: free and forward-sample generator rate equals the free generator's Lambda
    free_chk = bool(np.allclose(arr[~np.isclose(arr[:, 1], 3 * to), 0], lam_f))
    is_pulse = np.isclose(arr[:, 1], 3 * to)
    free = arr[~is_pulse]; pul = arr[is_pulse]
    assert len(pul) == n * N, (len(pul), n * N)
    pul_lam = pul[:, 0].reshape(n, N)
    gaps = np.diff(np.concatenate([[0.0], S['t']]))      # gap before each observation
    B = ev.BURN
    k = np.arange(B, n - 1)                                # observations with a following gap
    g_next = gaps[k + 1]
    att_free_members = N * lam_f * g_next
    att_pulse_members = pul_lam[k].sum(1) * 3 * to
    att_fwd = N * 16 * lam_f * g_next
    # chip-time ratio (device independent part): max over members of pulse chip time vs gap chip time
    ratio = pul_lam[k].max(1) * 3 * to / (lam_f * g_next)
    pul_max_att = pul_lam[k].max(1) * 3 * to             # per observation: slowest member's pulse attempts
    return dict(ls=ls, tau_obs=to, lam_free=lam_f, R6m16_001=out['R6m16_0.01'],
                att_free_members=float(np.mean(att_free_members)), att_pulse_members=float(np.mean(att_pulse_members)),
                att_fwd=float(np.mean(att_fwd)), pulse_lam_max_over_free_median=float(np.median(pul_lam[k].max(1) / lam_f)),
                pulse_lam_mean_over_free=float(np.mean(pul_lam[k] / lam_f)),
                ratio_median=float(np.median(ratio)), ratio_frac_fail=float(np.mean(ratio > 0.1)),
                ratio_q=[float(v) for v in np.quantile(ratio, [0.05, 0.5, 0.95])],
                gap_mean=float(np.mean(g_next)), qmin=qmin[0], qmax=qmax[0], nobs=int(len(k)), free_lambda_check=free_chk,
                ratio_all=[float(v) for v in ratio], pulse_max_att_all=[float(v) for v in pul_max_att],
                free_att_per_chain_all=[float(v) for v in lam_f * g_next])


if __name__ == '__main__':
    ref = {r['ls']: r['R6m16_0.01'] for r in json.load(open('results/phys/p1d_eval.json'))
           if r['kind'] == 'probe' and r['N'] == 64 and r['kappa'] == 1.0 and r['reg'] == 'primary'}
    with Pool(4) as pool:
        rows = pool.map(one, range(61, 85), chunksize=1)
    for r in rows:
        r['match_p1d'] = bool(r['R6m16_001'] == ref[r['ls']])
    json.dump(rows, open('results/phys/p4a_counts.json', 'w'), indent=0)
    print('all match P1d:', all(r['match_p1d'] for r in rows))
    for key in ('att_free_members', 'att_pulse_members', 'att_fwd', 'ratio_median', 'ratio_frac_fail', 'pulse_lam_max_over_free_median', 'qmin'):
        v = np.array([r[key] for r in rows]); print(key, 'median %.4g  range %.4g-%.4g' % (np.median(v), v.min(), v.max()))
