"""EX1 (plan v6): fix DW_ISCALE (c for WGc) and DW_EPS (eps for WGe) per rho from the selection set only,
and report the bootstrap SD used for the power statement. Not used for any judgement.

usage: python choose_ex1.py SEL_DIR OUT_JSON
"""
import glob, json, os, sys
import numpy as np

sel, out = sys.argv[1], sys.argv[2]
# grid fixed by the plan; c = 1 is WGs itself (same block draws, no clipping since the result is a convex
# combination), taken from the main runs. A missing grid point stops the script.
CGRID = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def load(prefix, rho):
    d = {}
    for f in glob.glob(os.path.join(sel, f'{prefix}_r{rho}_i*.json')):
        J = json.load(open(f)); d[J['inst']] = J['methods']
    return d


def boot_sd(a, b, B=20000, seed=20261228):
    a, b = np.asarray(a), np.asarray(b); n = len(a); rs = np.random.RandomState(seed)
    ix = rs.randint(n, size=(B, n))
    r = np.log(a[ix].mean(1) / b[ix].mean(1))
    return float(r.std() * np.sqrt(n))


res = {'c_grid': CGRID}
for rho in sorted({os.path.basename(f).split('_r')[1].split('_i')[0] for f in glob.glob(os.path.join(sel, 'main_r*'))}, key=float):
    M = load('main', rho)
    insts = sorted(M)
    gw = np.array([M[i]['WGw1024g']['diff_rate'] for i in insts])
    target = float(gw.mean())
    curve = []
    for c in CGRID:
        if c == 1.0:
            curve.append(float(np.mean([M[i]['WGs1024g']['diff_rate'] for i in insts]))); continue
        C = load(f'c{c:g}', rho)
        common = [i for i in insts if i in C]
        if len(common) != len(insts):
            raise SystemExit(f'missing Gc runs: rho {rho} c {c:g} has {len(common)}/{len(insts)}')
        for i in insts:        # files written after the env record was added must carry the same c
            env = C[i]['WGc1024g'].get('env')
            if env is not None and abs(float(env['DW_ISCALE']) - c) > 1e-9:
                raise SystemExit(f'DW_ISCALE mismatch: rho {rho} c {c:g} inst {i}')
        curve.append(float(np.mean([C[i]['WGc1024g']['diff_rate'] for i in insts])))
    # piecewise-linear in c; the first c at which the curve reaches the target; no extrapolation
    chosen, fail = None, False
    for (c0, d0), (c1, d1) in zip(zip(CGRID, curve), zip(CGRID[1:], curve[1:])):
        if d0 >= target:
            chosen = c0; break
        if d1 >= target:
            chosen = c0 + (c1 - c0) * (target - d0) / (d1 - d0); break
    if chosen is None:
        if curve[0] >= target:
            chosen = CGRID[0]
        else:
            chosen, fail = CGRID[-1], True
    R = lambda arm: [M[i][arm]['Rmean'] for i in insts]
    res[rho] = dict(n_inst=len(insts), insts=insts, gw_diff_rate=target, gs_diff_rate=float(np.mean([M[i]['WGs1024g']['diff_rate'] for i in insts])),
                    gc_curve=dict(zip([f'{c:g}' for c in CGRID], curve)), DW_ISCALE=round(float(chosen), 4), match_fail=fail,
                    DW_EPS=round(target, 4),
                    sel_ratio_gw_g1024=float(np.mean(R('WGw1024g')) / np.mean(R('WG1024g'))),
                    sel_sd_log_gw_g1024=boot_sd(R('WGw1024g'), R('WG1024g')),
                    sel_sd_log_gw_gs=boot_sd(R('WGw1024g'), R('WGs1024g')))
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
