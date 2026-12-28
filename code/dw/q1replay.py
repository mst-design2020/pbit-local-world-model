"""Q1 experiment A (plan v3): common-observation replay of WG-k for k = 1..1024.

usage: python q1replay.py N J snr rho inst T out.json [hist] [methods] [nchain]
  hist    : policy that makes the (route, observation) history: WG16 (TS, default) or FF (TS)
  methods : comma list, e.g. FF,FFmf,WG1,WG4,WG16,WG64,WG256,WG1024,WGg16,WGg1024
            WGt16 = tempered WG16 (field and J multiplied by tau, tau from env Q1_TAU)
  nchain  : independent chains per WG method (different initial states and seeds), default 1
Every belief sees the same history. Each day, before the day's observation, the predictive
marginals of all edges are scored against the simulator's true hidden state (log loss, Brier).
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dw1core import make_grid, dijkstra_path, obs_field, SNR, make_world, predict_field_refresh, gibbs_k2, nb_seed
from dw2run import adjacency, prior_marginals, FF2, H_PRIOR


def world(n, J, snr, rho, inst, T):
    """Same world, noise and initial state as dw2run.run."""
    g = make_grid(n); E = g['E']
    h = float(H_PRIOR['%d_%g' % (n, J)])
    q = prior_marginals(n, J, h, g)
    t0 = np.random.RandomState(10_000 + inst).uniform(1.0, 2.0, E)
    a, s = SNR[snr]
    nb_seed(int(np.random.RandomState([5, inst]).randint(2 ** 31 - 1)))
    x0 = (np.random.RandomState([6, inst]).random_sample(E) < q).astype(np.int8)
    gibbs_k2(x0, np.full(E, h), J, g['ptr'], g['idx'], g['order'], 1000, np.zeros(5, np.int64))
    xs, nflip = make_world(g, h, J, rho, T, x0, np.random.RandomState([1, inst]))
    noise = np.random.RandomState([2, inst]).normal(0, s, (T, E))
    return g, h, q, t0, a, s, xs, nflip, noise


def history(hist, g, h, J, q, t0, a, s, xs, noise, rho, inst, T):
    E, V = g['E'], g['n'] ** 2
    ptr, idx, order = g['ptr'], g['idx'], g['order']
    mus = t0[None, :] * (1.0 + a * xs)
    gam = float(np.exp(-rho))
    ons, dHs = [], []
    D = np.zeros(E); x = None; ff = None
    for t in range(T):
        rng = np.random.RandomState([3, inst, t])
        nb_seed(int(np.random.RandomState([4, inst, t]).randint(2 ** 31 - 1)))
        if hist == 'FF':
            if t == 0:
                ff = FF2(g, h, J, q)
            else:
                ff.predict(rho)
            xsmp = (rng.random_sample(E) < ff.p).astype(np.int8)
        else:
            if t == 0:
                x = (rng.random_sample(E) < q).astype(np.int8)
            else:
                D = predict_field_refresh(D, q, gam)
            gibbs_k2(x, h + D, J, ptr, idx, order, 16, np.zeros(5, np.int64))
            xsmp = x
        mask = dijkstra_path(t0 * (1.0 + a * xsmp), g['aptr'], g['anode'], g['aedge'], g['src'], g['dst'], V)
        on = np.nonzero(mask)[0]
        dH = obs_field(mus[t, on] + noise[t, on], t0[on], a, s)
        if hist == 'FF':
            ff.update(on, dH)
        else:
            D = D.copy(); D[on] += dH
        ons.append(on); dHs.append(dH)
    return ons, dHs


def score(M, xs):
    pc = np.clip(M, 1e-6, 1 - 1e-6)
    ll = -(xs * np.log(pc) + (1 - xs) * np.log(1 - pc)).mean(1)
    br = ((M - xs) ** 2).mean(1)
    ent = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc)).mean(1)
    return ll, br, ent


def replay_chain(kind, k, tau, chain, g, h, J, q, A, rho, inst, ons, dHs, T):
    E = g['E']; ptr, idx, order = g['ptr'], g['idx'], g['order']
    gam = float(np.exp(-rho))
    rs = np.random.RandomState([7, inst, k, chain, int(round(tau * 1000)), {'WG': 0, 'WGg': 1, 'WGt': 2}[kind]])
    nb_seed(int(rs.randint(2 ** 31 - 1)))
    D = np.zeros(E); x = (rs.random_sample(E) < q).astype(np.int8)
    M = np.zeros((T, E))
    for t in range(T):
        if t > 0:
            D = gam * D if kind == 'WGg' else predict_field_refresh(D, q, gam)
        Hf = tau * (h + D); Jt = tau * J
        rb = np.zeros(E)
        for _ in range(k):
            gibbs_k2(x, Hf, Jt, ptr, idx, order, 1, np.zeros(5, np.int64))
            rb += 1.0 / (1.0 + np.exp(-np.clip(Hf + Jt * (A @ x), -500, 500)))
        M[t] = rb / k
        D = D.copy(); D[ons[t]] += dHs[t]
    return M


def main():
    n, J, snr, rho, inst, T = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    outp = sys.argv[7]
    hist = sys.argv[8] if len(sys.argv) > 8 else 'WG16'
    methods = (sys.argv[9] if len(sys.argv) > 9 else 'FF,FFmf,WG1,WG4,WG16,WG64,WG256,WG1024,WGg16,WGg1024').split(',')
    nchain = int(sys.argv[10]) if len(sys.argv) > 10 else 1
    tau_env = float(os.environ.get('Q1_TAU', 'nan'))
    g, h, q, t0, a, s, xs, nflip, noise = world(n, J, snr, rho, inst, T)
    A = adjacency(g)
    ons, dHs = history(hist, g, h, J, q, t0, a, s, xs, noise, rho, inst, T)
    out = dict(n=n, J=J, snr=snr, rho=rho, inst=inst, T=T, hist=hist, nflip=int(nflip),
               nobs=int(sum(len(o) for o in ons)), uniq_obs=int(len(np.unique(np.concatenate(ons)))), methods={})
    for m in methods:
        t1 = time.time()
        if m in ('FF', 'FFmf'):
            ff = FF2(g, h, J, q, meanfield=(m == 'FFmf'))
            Ms = [np.zeros((T, g['E']))]
            for t in range(T):
                if t > 0:
                    ff.predict(rho)
                Ms[0][t] = ff.p
                ff.update(ons[t], dHs[t])
        else:
            kind = 'WGt' if m.startswith('WGt') else ('WGg' if m.startswith('WGg') else 'WG')
            k = int(m[len(kind):])
            tau = tau_env if kind == 'WGt' else 1.0
            if kind == 'WGt' and not np.isfinite(tau):
                raise SystemExit('WGt needs Q1_TAU')
            Ms = [replay_chain(kind, k, tau, c, g, h, J, q, A, rho, inst, ons, dHs, T) for c in range(nchain)]
        recs = []
        for M in Ms:
            ll, br, ent = score(M, xs)
            recs.append(dict(logloss=float(ll.mean()), brier=float(br.mean()), entropy=float(ent.mean()),
                             logloss2=float(ll[T // 2:].mean()), daily_ll=[round(float(v), 5) for v in ll]))
        rec = dict(recs[0]); rec['sec'] = time.time() - t1
        if len(Ms) > 1:
            rec['chains'] = [{kk: r[kk] for kk in ('logloss', 'brier', 'entropy')} for r in recs]
            Mbar = np.mean(Ms, 0)
            rec['chain_sd_marg'] = float(np.std(Ms, 0, ddof=1).mean())
            ll, br, _ = score(Mbar, xs)
            rec['pooled'] = dict(logloss=float(ll.mean()), brier=float(br.mean()))
        if kind_tau := (tau_env if m.startswith('WGt') else None):
            rec['tau'] = kind_tau
        out['methods'][m] = rec
    json.dump(out, open(outp, 'w'))


if __name__ == '__main__':
    main()
