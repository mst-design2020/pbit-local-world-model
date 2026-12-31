"""PLAN P4b v4.6 section 2-3: analysis of the accuracy runs (each step run once, in this order).
  python3 code/phys/p4b_select.py codecheck   -> results/phys/p4b_codecheck_result.json
  python3 code/phys/p4b_select.py lock [N]    -> results/phys/p4b_lock_N{N}.json  (reads seeds 201-224 only)
  python3 code/phys/p4b_select.py confirm [N] -> results/phys/p4b_confirm_N{N}.json (needs the lock file; seeds 225-248)
Score: Delta/G = (L - L_exact) / (L_prior - L_exact) per world seed, losses per observation, the 4 replicates averaged
before the ratio (H1 rule); a method passes if the median over seeds is <= 0.1 on both the sensor and the hidden score."""
import sys, json, hashlib, numpy as np

GATE = 0.1; NB = 10000; BSEED = 20261231
# Seeds 201-203 were seen before registration (timing test, code review check); they are replaced by 249-251 and
# excluded from every registered analysis (OSF departure, made before any selection result).
SEL = sorted([s for s in range(201, 225) if s not in (201, 202, 203)] + [249, 250, 251]); CONF = range(225, 249)
RATIOS = ['1', '3', '10', '30', '100']; RUNGS = ['12', '16', '32']
TOLS = ['0.01', '0.001', '0.0001', '1e-05', '1e-06', '1e-07', '1e-08', '1e-09', '1e-10', '1e-13']


def dg(d, s, h):
    return ((s - d['exact_s']) / (d['prior_s'] - d['exact_s']), (h - d['exact_h']) / (d['prior_h'] - d['exact_h']))


def rep_dg(d, reps):
    return dg(d, np.mean([r['s'] for r in reps]), np.mean([r['h'] for r in reps]))


def boot_median(x, rng):
    x = np.asarray(x); idx = rng.integers(0, len(x), (NB, len(x)))
    m = np.median(x[idx], 1); return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def summarize(vals):
    """vals: list of (sensor, hidden) per seed."""
    a = np.array(vals); rng = np.random.default_rng(BSEED)
    out = dict(sensor=float(np.median(a[:, 0])), hidden=float(np.median(a[:, 1])),
               sensor_ci=boot_median(a[:, 0], rng), hidden_ci=boot_median(a[:, 1], rng),
               frac_le_gate=[float(np.mean(a[:, 0] <= GATE)), float(np.mean(a[:, 1] <= GATE))])
    out['pass'] = bool(out['sensor'] <= GATE and out['hidden'] <= GATE)
    return out


def table(rows):
    T = dict(ideal=summarize([rep_dg(d, d['ideal']) for d in rows]))
    T['cells'] = {r: summarize([rep_dg(d, d['cells'][r]) for d in rows]) for r in RATIOS}
    T['d1'] = {b: summarize([rep_dg(d, d['d1'][b]) for d in rows]) for b in RUNGS}
    if 'E' in rows[0]:
        T['E'] = {t: summarize([dg(d, d['E'][t]['s'], d['E'][t]['h']) for d in rows]) for t in TOLS}
        T['E_terms_mean'] = {t: float(np.mean([d['E'][t]['terms_mean'] for d in rows])) for t in TOLS}
    return T


def codecheck():
    C = {d['seed']: d for d in json.load(open('results/phys/p4b_codecheck_N128.json'))}
    H = {d['seed']: d for d in json.load(open('results/phys/h1_eval_runs.json'))
         if d['L'] == 4 and d['m_obs'] == 4 and d['q'] == 0.05 and d['r_obs'] == 0.5 and abs(d['beta'] - 0.44068679350977147) < 1e-9}
    seeds = sorted(C); assert seeds == list(range(101, 125)) and all(s in H for s in seeds)
    ctl = np.array([rep_dg(H[s], C[s]['ideal']) for s in seeds]); sto = np.array([rep_dg(H[s], H[s]['pf']['128']) for s in seeds])
    rng = np.random.default_rng(BSEED); idx = rng.integers(0, 24, (NB, 24))
    res = {}
    for j, nm in enumerate(('sensor', 'hidden')):
        diff = np.median(ctl[idx, j], 1) - np.median(sto[idx, j], 1)
        ci = [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]
        res[nm] = dict(control=float(np.median(ctl[:, j])), stored=float(np.median(sto[:, j])),
                       diff=float(np.median(ctl[:, j]) - np.median(sto[:, j])), ci=ci, inside=bool(-0.02 <= ci[0] and ci[1] <= 0.02))
    res['pass'] = res['sensor']['inside'] and res['hidden']['inside']
    json.dump(res, open('results/phys/p4b_codecheck_result.json', 'w'), indent=1); print(json.dumps(res, indent=1))


def load(N, seeds):
    rows = [d for d in json.load(open(f'results/phys/p4b_select_N{N}.json')) if d['seed'] in seeds]
    assert sorted(d['seed'] for d in rows) == sorted(seeds), 'missing seeds'
    return sorted(rows, key=lambda d: d['seed'])


def lock(N):
    rows = load(N, SEL)                         # 225-248 (and 201-203) are not read here
    h = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    T = table(rows)
    passing = [T['cells'][r]['pass'] for r in RATIOS]
    rstar = next((RATIOS[i] for i in range(len(RATIOS)) if all(passing[i:])), None)
    rung = next((b for b in RUNGS if T['d1'][b]['pass']), None)
    tol = None
    if 'E' in T:
        ok = [t for t in TOLS if T['E'][t]['pass']]
        tol = ok[0] if ok else None             # TOLS run loose to strict: the first passing is the largest tolerance
    res = dict(N=N, selection_seeds=SEL, sha256_selection=h, ideal_pass=T['ideal']['pass'], r_star=rstar, d1_rung=rung, E_tol_32bit=tol, table=T)
    json.dump(res, open(f'results/phys/p4b_lock_N{N}.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'table'}, indent=1))


def confirm(N):
    L = json.load(open(f'results/phys/p4b_lock_N{N}.json'))
    assert hashlib.sha256(json.dumps(load(N, SEL), sort_keys=True).encode()).hexdigest() == L['sha256_selection']
    rows = load(N, CONF); T = table(rows)
    lock_hash = hashlib.sha256(open(f'results/phys/p4b_lock_N{N}.json', 'rb').read()).hexdigest()
    res = dict(N=N, lock=dict(r_star=L['r_star'], d1_rung=L['d1_rung'], E_tol_32bit=L['E_tol_32bit']), lock_sha256=lock_hash,
               ideal_pass=T['ideal']['pass'], ideal_pass_selection=L['ideal_pass'],
               fallback_required=bool(not (L['ideal_pass'] and T['ideal']['pass'])),   # plan section 2: N not robust
               H_eligible=bool(L['r_star'] is not None and T['cells'][L['r_star']]['pass']),
               D1_eligible=bool(L['d1_rung'] is not None and T['d1'][L['d1_rung']]['pass']),
               table=T)
    if 'E' in T:
        res['E_variant'] = ('32bit_' + L['E_tol_32bit']) if (L['E_tol_32bit'] is not None and T['E'][L['E_tol_32bit']]['pass']) else 'float64_1e-13'
    else:   # E does not depend on N: under the N = 256 fallback its variant comes from the N = 128 confirmation
        res['E_variant'] = json.load(open('results/phys/p4b_confirm_N128.json'))['E_variant']
    if L['r_star'] is not None:
        res['asym_at_r_star_reported'] = summarize([rep_dg(d, d['cells_asym'][L['r_star']]) for d in rows])
        L_sel = load(N, SEL)
        res['asym_at_r_star_selection_reported'] = summarize([rep_dg(d, d['cells_asym'][L['r_star']]) for d in L_sel])
    json.dump(res, open(f'results/phys/p4b_confirm_N{N}.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'table'}, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    dict(codecheck=codecheck, lock=lambda: lock(N), confirm=lambda: confirm(N))[cmd]()
