"""EX2 (plan v9) stage 0, descriptive: best fixed b per rho, the single best b* (geometric mean over rho), the
lookup table, and the cross-validated gain g of the table over b* (selection half 2001-2024, measurement half
2025-2048), with a one-sided 90% seed-bootstrap lower bound. Stop rule: g < 5% or lower bound <= 0.
Also reports g for 20 other random splits (descriptive). Outputs results/dw/ex2/stage0_summary.json."""
import glob, json, os, re, sys
import numpy as np

D = os.path.join(os.path.dirname(__file__), '../../results/dw/ex2/stage0')
BS = [2 ** i for i in range(11)]
RHOS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
SEEDS = list(range(2001, 2049))
NB, BOOT_SEED, NSPLIT = 20000, 20261229, 20

R = np.full((len(BS), len(RHOS), len(SEEDS)), np.nan)
for f in glob.glob(D + '/b*_r*_i*.json'):
    b, r, i = re.search(r'b(\d+)_r([\d.]+)_i(\d+)\.json$', f).groups()
    R[BS.index(int(b)), RHOS.index(float(r)), SEEDS.index(int(i))] = list(json.load(open(f))['methods'].values())[0]['Rmean']
miss = int(np.isnan(R).sum())
if miss:
    sys.exit('missing %d runs' % miss)


def choose(idx):
    m = R[:, :, idx].mean(2)                          # seed-mean regret, (b, rho)
    bstar = int(np.argmin(np.log(m).mean(1)))         # best single b by geometric mean over rho
    table = m.argmin(0)                               # best b per rho
    return bstar, table


def gain(idx, bstar, table):
    m = R[:, :, idx].mean(2)
    lt = np.log(m[table, np.arange(len(RHOS))]); ls = np.log(m[bstar])
    return 1.0 - float(np.exp((lt - ls).mean()))


sel, mea = np.arange(24), np.arange(24, 48)
bs_sel, tb_sel = choose(sel)
g = gain(mea, bs_sel, tb_sel)
rng = np.random.RandomState(BOOT_SEED)
gb = np.array([gain(rng.choice(mea, len(mea)), bs_sel, tb_sel) for _ in range(NB)])
lo90 = float(np.quantile(gb, 0.10))
rs = np.random.RandomState(BOOT_SEED + 1)
gs = []
for _ in range(NSPLIT):
    p = rs.permutation(48); b1, t1 = choose(p[:24]); gs.append(gain(p[24:], b1, t1))
bs_all, tb_all = choose(np.arange(48))
m = R.mean(2)
out = dict(
    seed_mean_regret={str(BS[b]): {str(RHOS[j]): float(m[b, j]) for j in range(len(RHOS))} for b in range(len(BS))},
    best_b_per_rho_all48={str(RHOS[j]): BS[tb_all[j]] for j in range(len(RHOS))},
    bstar_all48=BS[bs_all],
    cv=dict(bstar_sel=BS[bs_sel], table_sel={str(RHOS[j]): BS[tb_sel[j]] for j in range(len(RHOS))},
            g=g, g_lower90_one_sided=lo90, other_splits_g=gs),
    stop=bool(g < 0.05 or lo90 <= 0))
json.dump(out, open(os.path.join(D, '../stage0_summary.json'), 'w'), indent=1)
print(json.dumps({k: out[k] for k in ('best_b_per_rho_all48', 'bstar_all48', 'stop')}), json.dumps(out['cv'])[:400])
for b in range(len(BS)):
    print('%5d' % BS[b], ' '.join('%.4f' % m[b, j] for j in range(len(RHOS))))
