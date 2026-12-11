"""s17 step 0a (12-10): calibrate the 'remaining movement' stop quantity on made-up input series, before touching the network.

Same update order as s12.Net.step for one state: m += (x-m)/n, mf += (x-mf)/tau0, ms += (x-ms)/max(n/2,1),
jump if |mf-m| > sqrt(2 log(n NS)) * sem_f  ->  n = tau0, m = ms = mf; else n = min(n+1, n_max).
Variance bookkeeping (plan v4): with the coefficients actually used, a = 1/n, b = 1/max(n/2,1), f = 1/tau0 and s2 = m(1-m)/K,
  Wm <- (1-a)^2 Wm + a^2 s2,  Ws <- (1-b)^2 Ws + b^2 s2,  C <- (1-a)(1-b) C + a b s2,  Wf <- (1-f)^2 Wf + f^2 s2;
  at a jump Wm = Ws = C = Wf (all three averages are set to mf).
  err = 2 max(|ms-m| - sqrt(2/pi) sqrt(Wm+Ws-2C), 0) + sqrt(Wm);  'settled' = err <= delta * m.
The v3 fixed-form version (sigma/sqrt(6n), sigma/sqrt(2n)) is computed alongside.
Input x_t = mean of K 0/1 replicas with probability p_t. Conditions: iid; time-correlated (each replica keeps its last
value with probability rho); linear drift of p; a step of p (with the jump rule, and with the jump rule switched off).
Run: python s17_calib.py > out.txt   (a few minutes)
12-11 (review of Follow-up 5): also computes errf, the exact quantity of MoveNet.resid in s16.py (no variance floor, lag-1 correlation
measured by the state with vx, dx and coefficient a, inflation (1+rho)/(1-rho), rho clipped to [0, 1-1e-9]), and adds two conditions:
anti-correlated replicas and a drift that reverses.
"""
import numpy as np, json, sys

K, TAU0, NMAX, NS, DELTA = 16, 20, 2000, 256, 0.05
R, T = 4000, 4000
CHECK = [100, 300, 1000, 1500, 1520, 1600, 2000, 3000, 3999]


def run(pfun, rho=0.0, jump=True, seed=0, anti=0.0):
    rng = np.random.default_rng(seed)
    p0 = pfun(0); w = rng.random((R, K)) < p0
    x = w.mean(1); m = x.copy(); mf = x.copy(); ms = x.copy(); n = np.full(R, float(TAU0))
    s2 = np.maximum(m * (1 - m), 1.0 / K) / K
    Wm = s2.copy(); Ws = s2.copy(); C = s2.copy(); Wf = s2.copy()   # start: all three averages equal one sample x_0
    Gm = np.zeros(R); Gs = np.zeros(R); Gf = np.zeros(R)   # lag per unit slope of the input mean, followed with the same coefficients
    v0 = m * (1 - m) / K   # network path (MoveNet.track_reset): no floor
    Wm2 = v0.copy(); Ws2 = v0.copy(); C2 = v0.copy(); Wf2 = v0.copy(); vx = v0.copy(); dx = 2 * v0; xprev = None
    out = {}
    for t in range(1, T):
        p = pfun(t)
        if rho > 0:
            keep = rng.random((R, K)) < rho; w = np.where(keep, w, rng.random((R, K)) < p)
        elif anti > 0:   # a replica flips its last value with probability anti, else draws afresh (negative lag-1 correlation)
            flip = rng.random((R, K)) < anti; q = (p - anti * (1 - p)) / (1 - anti)   # fresh draws with q keep the mean at p
            w = np.where(flip, ~w, rng.random((R, K)) < q)
        else:
            w = rng.random((R, K)) < p
        x = w.mean(1)
        s2 = np.maximum(m * (1 - m), 1.0 / K) / K   # input variance read from the current average (what the network can know)
        a = 1.0 / n; b = 1.0 / np.maximum(n / 2, 1.0); f = 1.0 / TAU0
        Wm = (1 - a) ** 2 * Wm + a * a * s2; Ws = (1 - b) ** 2 * Ws + b * b * s2
        C = (1 - a) * (1 - b) * C + a * b * s2; Wf = (1 - f) ** 2 * Wf + f * f * s2
        Gm = (1 - a) * (Gm + 1); Gs = (1 - b) * (Gs + 1); Gf = (1 - f) * (Gf + 1)
        v2 = m * (1 - m) / K
        Wm2 = (1 - a) ** 2 * Wm2 + a * a * v2; Ws2 = (1 - b) ** 2 * Ws2 + b * b * v2
        C2 = (1 - a) * (1 - b) * C2 + a * b * v2; Wf2 = (1 - f) ** 2 * Wf2 + f * f * v2
        m = m + (x - m) * a; mf = mf + (x - mf) * f; ms = ms + (x - ms) * b
        if jump:
            sem_f = np.sqrt((mf * (1 - mf) + 1.0 / (K * TAU0)) / (K * TAU0))
            J = np.abs(mf - m) > np.sqrt(2 * np.log(np.maximum(n, 2.0) * NS)) * sem_f
        else:
            J = np.zeros(R, bool)
        n = np.where(J, float(TAU0), np.minimum(n + 1, NMAX)); m[J] = mf[J]; ms[J] = mf[J]
        Wm[J] = Wf[J]; Ws[J] = Wf[J]; C[J] = Wf[J]; Gm[J] = Gf[J]; Gs[J] = Gf[J]
        if xprev is not None:   # same order as MoveNet.step: after the averages, with the coefficient a of this update
            vx += ((x - m) ** 2 - vx) * a; dx += ((x - xprev) ** 2 - dx) * a
        xprev = x.copy()
        Wm2[J] = Wf2[J]; Ws2[J] = Wf2[J]; C2[J] = Wf2[J]
        if t in CHECK:
            d = ms - m; Wd = np.maximum(Wm + Ws - 2 * C, 0)
            err = 2 * np.maximum(np.abs(d) - np.sqrt(2 / np.pi) * np.sqrt(Wd), 0) + np.sqrt(Wm)
            fac = Gm / np.maximum(Gm - Gs, 1e-12)   # lag of m = (ms - m) * Gm / (Gm - Gs) for a linear trend; = 2 once n is at n_max
            errg = fac * np.maximum(np.abs(d) - np.sqrt(2 / np.pi) * np.sqrt(Wd), 0) + np.sqrt(Wm)
            stg = errg <= DELTA * m
            rhoh = np.clip(1 - dx / (2 * np.maximum(vx, 1e-300)), 0, 1 - 1e-9); r = (1 + rhoh) / (1 - rhoh)
            Wd2 = np.maximum(Wm2 + Ws2 - 2 * C2, 0)
            errf = fac * np.maximum(np.abs(d) - np.sqrt(2 / np.pi) * np.sqrt(r * Wd2), 0) + np.sqrt(r * Wm2)   # = MoveNet.resid
            stf = errf <= DELTA * m
            sig = np.sqrt(m * (1 - m) / K)
            err3 = 2 * np.maximum(np.abs(d) - np.sqrt(2 / np.pi) * sig / np.sqrt(6 * n), 0) + sig / np.sqrt(2 * n)
            true_err = np.abs(m - p)            # distance of the average from the input's present mean
            Em = m.mean(); lag = Em - p
            st = err <= DELTA * m; st3 = err3 <= DELTA * m; bad = true_err > DELTA * p
            out[t] = dict(p=round(p, 4), n_med=float(np.median(n)), jumps=float((n == TAU0).mean()),
                          sd_d=float(d.std()), pred_sd_d=float(np.sqrt(Wd.mean())), pred3_sd_d=float(np.mean(sig / np.sqrt(6 * n))),
                          sd_m=float(m.std()), pred_sd_m=float(np.sqrt(Wm.mean())), pred3_sd_m=float(np.mean(sig / np.sqrt(2 * n))),
                          lag=float(lag), est_lag=float(-2 * d.mean()), est_lag_g=float(-(fac * d).mean()), fac=float(np.median(fac)),
                          cover_f=float((true_err <= errf).mean()), settled_f=float(stf.mean()), false_settle_f=float((stf & bad).mean()),
                          rho_med=float(np.median(rhoh)), rho_clip0=float((rhoh == 0).mean()), sd_m_pred_f=float(np.sqrt((r * Wm2).mean())), sd_d_pred_f=float(np.sqrt((r * Wd2).mean())), sd_d_pred_raw=float(np.sqrt(Wd2.mean())),
                          cover_g=float((true_err <= errg).mean()), settled_g=float(stg.mean()), false_settle_g=float((stg & bad).mean()),
                          cover=float((true_err <= err).mean()), cover3=float((true_err <= err3).mean()),
                          settled=float(st.mean()), settled3=float(st3.mean()),
                          false_settle=float((st & bad).mean()), false_settle3=float((st3 & bad).mean()), bad=float(bad.mean()))
    return out


def main():
    conds = {
        'iid': dict(pfun=lambda t: 0.3),
        'corr_rho0.5': dict(pfun=lambda t: 0.3, rho=0.5),
        'corr_rho0.9': dict(pfun=lambda t: 0.3, rho=0.9),
        'drift': dict(pfun=lambda t: 0.2 + 0.2 * t / T),
        'step_jump': dict(pfun=lambda t: 0.3 if t < 1500 else 0.45),
        'step_nojump': dict(pfun=lambda t: 0.3 if t < 1500 else 0.45, jump=False),
        'anticorr': dict(pfun=lambda t: 0.3, anti=0.3),
        'drift_reverse': dict(pfun=lambda t: 0.2 + 0.2 * (t / 2000 if t < 2000 else (T - t) / 2000)),
    }
    res = {}
    for name, kw in conds.items():
        res[name] = run(**kw); print('##', name, flush=True)
        for t, r in res[name].items():
            print(t, ' '.join(f'{k}={v:.4g}' for k, v in r.items()), flush=True)
    json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else 'calib.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
