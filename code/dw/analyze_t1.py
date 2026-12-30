"""T1 (plan PLAN_T1_v1.md) confirmatory analysis, run once after all files exist.
Seeds SEED0 .. SEED0+N-1 (argv[1] N, argv[2] SEED0, fixed in the plan), 8 rho from results/dw/ex2/frozen.json.
Primary: G_hat = geometric mean over rho of (seed-mean D_A / seed-mean bstar), both with the rho_hat belief.
Paired seed bootstrap (seeds resampled jointly across rho and arms), 20000 resamples, numpy seed 20270101, two-sided
95%: supported if the 97.5th percentile < 1, not supported (D_A worse) if the 2.5th percentile > 1, otherwise
inconclusive. Same definition and decision rule as EX2 H1. Everything else is descriptive (intervals from the same
bootstrap): G_true (true-rho belief, replication of EX2 on new seeds), harm of the wrong belief for each rule
(D_A/D_A_true, bstar/bstar_true), interaction G_hat/G_true, per-rho ratios, ratios grouped by |log(rho/rho_hat)|,
G1024 and Gw against bstar (rho_hat belief), rule collapse (share of days t >= DW_WARM with b at 1 or 1024 under
D_A), zero-regret counts. A seed missing any arm at any rho is dropped and listed. Stops on any mismatch of seed,
rho, T, rho_hat, the recorded rule settings, or the recorded block length. Writes results/dw/t1/summary.json."""
import json, math, os, sys
import numpy as np
from ex2stats import boot_idx
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/dw')
fz = json.load(open(ROOT + '/ex2/frozen.json'))
RH = [float(r) for r in fz['table']]
RHO_HAT = math.exp(sum(math.log(r) for r in RH) / len(RH))
N, SEED0 = int(sys.argv[1]), int(sys.argv[2]); SEEDS = list(range(SEED0, SEED0 + N))
ARMS = ['D_A', 'bstar', 'G1024', 'Gw', 'D_A_true', 'bstar_true']
NB, BSEED = 20000, 20270101
RULE = dict(DW_HLONG_CAP=fz['DW_HLONG_CAP'], DW_WARM=fz['DW_WARM'], DW_BSTAR=fz['bstar'],
            **{k: v for k, v in fz['rules']['D_A'].items() if k.startswith('DW_')})
WARM = int(fz['DW_WARM'])


def same(x, v):
    try:
        return abs(float(x) - float(v)) <= 1e-9 * max(1.0, abs(float(v)))
    except (TypeError, ValueError):
        return str(x) == str(v)


raw, bs_ends, missing = {}, {}, []
for a in ARMS:
    base, hat = a.replace('_true', ''), not a.endswith('_true')
    for r in RH:
        for i in SEEDS:
            f = '%s/t1/eval/%s_r%g_i%d.json' % (ROOT, a, r, i)
            if not os.path.exists(f):
                missing.append(f); continue
            d = json.load(open(f))
            if d['inst'] != i or abs(d['rho'] - r) > 1e-12 or d['T'] != 1000:
                sys.exit('mismatch ' + f)
            if not same(d.get('rho_hat'), RHO_HAT if hat else r):
                sys.exit('rho_hat mismatch ' + f)
            m = list(d['methods'].values())[0]
            if base == 'D_A':
                env = m['ex2']['env']
                for k, v in RULE.items():
                    if not same(env.get(k), v):
                        sys.exit('setting mismatch %s %s' % (f, k))
                if hat:
                    b = np.array(m['ex2']['b'][WARM:]); bs_ends[(r, i)] = float(np.mean((b == 1) | (b == 1024)))
            else:
                bb = {'bstar': fz['bstar'], 'G1024': 1024, 'Gw': 16}[base]
                ok = ('WG1024g' in d['methods']) if bb >= 1024 else same(m.get('env', {}).get('DW_WIN'), bb)
                if not ok:
                    sys.exit('block length mismatch ' + f)
            raw[(a, r, i)] = m['Rmean']
drop = sorted({i for i in SEEDS for a in ARMS for r in RH if (a, r, i) not in raw})
keep = [i for i in SEEDS if i not in drop]
X = {a: np.array([[raw[(a, r, i)] for r in RH] for i in keep]) for a in ARMS}   # (seed, rho)
idx = boot_idx(np.random.RandomState(BSEED), len(keep), NB)


def gm(num, den, ix=None):
    a = X[num] if ix is None else X[num][ix]; b = X[den] if ix is None else X[den][ix]
    return np.exp(np.log(a.mean(-2) / b.mean(-2)).mean(-1))


def est(num, den):
    g = float(gm(num, den)); gb = gm(num, den, idx)
    return dict(G=g, ci95=[float(np.quantile(gb, .025)), float(np.quantile(gb, .975))]), gb


H, gbh = est('D_A', 'bstar')
H['decision'] = 'supported' if H['ci95'][1] < 1 else ('not supported' if H['ci95'][0] > 1 else 'inconclusive')
desc = {}
for k, (n_, d_) in dict(G_true=('D_A_true', 'bstar_true'), harm_D_A=('D_A', 'D_A_true'), harm_bstar=('bstar', 'bstar_true'),
                        G1024_vs_bstar=('G1024', 'bstar'), Gw_vs_bstar=('Gw', 'bstar')).items():
    desc[k], _ = est(n_, d_)
_, gbt = est('D_A_true', 'bstar_true')
inter = gbh / gbt
desc['interaction_Ghat_over_Gtrue'] = dict(G=float(H['G'] / desc['G_true']['G']),
                                           ci95=[float(np.quantile(inter, .025)), float(np.quantile(inter, .975))])
per_rho = {}
for j, r in enumerate(RH):
    def rr(n_, d_):
        v = float(X[n_][:, j].mean() / X[d_][:, j].mean())
        b = X[n_][idx, j].mean(1) / X[d_][idx, j].mean(1)
        return dict(ratio=v, ci95=[float(np.quantile(b, .025)), float(np.quantile(b, .975))])
    per_rho['%g' % r] = dict(abs_log_mis=abs(math.log(r / RHO_HAT)), D_A_over_bstar_hat=rr('D_A', 'bstar'),
                             D_A_over_bstar_true=rr('D_A_true', 'bstar_true'),
                             diff_hat=float(X['D_A'][:, j].mean() - X['bstar'][:, j].mean()),
                             collapse_share_mean=float(np.mean([bs_ends[(r, i)] for i in keep])))
zero = {a: int((X[a] == 0).sum()) for a in ARMS}
out = dict(plan='T1 v1', N=N, seed0=SEED0, rho_hat=RHO_HAT, dropped_seeds=drop, n_missing_files=len(missing),
           primary=H, descriptive=desc, per_rho=per_rho, zero_regret_counts=zero,
           seed_mean={a: {'%g' % r: float(X[a][:, j].mean()) for j, r in enumerate(RH)} for a in ARMS})
os.makedirs(ROOT + '/t1', exist_ok=True)
json.dump(out, open(ROOT + '/t1/summary.json', 'w'), indent=1)
print(json.dumps(dict(primary=H, G_true=desc['G_true'], interaction=desc['interaction_Ghat_over_Gtrue'])))
