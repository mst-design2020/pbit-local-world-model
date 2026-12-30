"""T1 job list (plan PLAN_T1_v2.md): frozen EX2 arms moved to a belief with a fixed, wrong rate rho_hat.
Each output line: <outfile> <rho> <seed> <method> <ENV=VAL,...>; run by run_ex2_jobs.sh.
rho_hat = geometric mean of the EX2 evaluation rho grid (from results/dw/ex2/frozen.json), fixed before any T1 data.
Arms with belief rho_hat: D_A, bstar, G1024, Gw. Arms with the true-rho belief (same seeds): D_A_true, bstar_true.
Seeds: SEED0 .. SEED0+N-1 (argv[1] = N, argv[2] = SEED0); outputs in results/dw/t1/eval."""
import json, math, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/dw')
fz = json.load(open(ROOT + '/ex2/frozen.json'))
RH = [float(r) for r in fz['table']]
RHO_HAT = math.exp(sum(math.log(r) for r in RH) / len(RH))
N, SEED0 = int(sys.argv[1]), int(sys.argv[2])
bs = int(fz['bstar'])
ARMS = ['D_A', 'bstar', 'G1024', 'Gw', 'D_A_true', 'bstar_true']
for r in RH:
    for i in range(SEED0, SEED0 + N):
        for arm in ARMS:
            base = arm.replace('_true', '')
            env = dict(DW_SHADOW=1024)
            if base == 'D_A':
                meth = 'WGD1024g'
                env.update(DW_HLONG_CAP=fz['DW_HLONG_CAP'], DW_WARM=fz['DW_WARM'], DW_BSTAR=bs)
                env.update({k: v for k, v in fz['rules']['D_A'].items() if k.startswith('DW_')})
            else:
                b = {'bstar': bs, 'G1024': 1024, 'Gw': 16}[base]
                meth, e2 = ('WG1024g', {}) if b >= 1024 else ('WGw1024g', dict(DW_WIN=b))
                env.update(e2)
            if not arm.endswith('_true'):
                env['DW_RHO_HAT'] = repr(RHO_HAT)
            print('%s/t1/eval/%s_r%g_i%d.json %g %d %s %s' % (ROOT, arm, r, i, r, i, meth,
                                                             ','.join('%s=%s' % kv for kv in env.items())))
