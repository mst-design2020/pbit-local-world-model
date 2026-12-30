"""T2a job lists (plan plans/dw/t2/PLAN_T2a_v1.md). Lines: OUT RHO SEED METHOD ENV (for run_ex2_jobs.sh).
usage: gen_t2_jobs.py stage0 > /tmp/t2s0.txt     (seeds 2501-2548; 0a, 0b prediction-only, 0b table-only, baseline)
       gen_t2_jobs.py eval FROZEN_T2_JSON > /tmp/t2eval.txt   (seeds 2601-2792, six arms; kappa/calibration frozen)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
fz = json.load(open(os.path.join(HERE, '..', '..', 'results', 'dw', 'ex2', 'frozen.json')))
RHOS = sorted(float(r) for r in fz['table'])
KS = ['0.25', '0.5', '0.7071067811865476', '1.4142135623730951', '2', '4']   # 1/4, 1/2, 2^-0.5, 2^0.5, 2, 4
M = 'WGT1024g'


def line(d, name, r, i, env):
    out = os.path.join(HERE, '..', '..', 'results', 'dw', 't2', d, '%s_r%g_i%d.json' % (name, r, i))
    print(out, '%g' % r, i, M, ','.join('%s=%s' % kv for kv in env.items()))


if sys.argv[1] == 'stage0':
    for i in range(2501, 2549):
        for r in RHOS:
            line('stage0', 'Ebs', r, i, dict(DW_T2_PRED='est', DW_T2_B='bstar'))
            line('stage0', 'Etab', r, i, dict(DW_T2_PRED='est', DW_T2_B='tab_est'))
            line('stage0', 'Ttab', r, i, dict(DW_T2_PRED='true', DW_T2_B='tab_true'))
            line('stage0', 'Tbs', r, i, dict(DW_T2_PRED='true', DW_T2_B='bstar'))
            for k in KS:
                line('stage0', 'PkTtab%s' % k, r, i, dict(DW_T2_PRED='true', DW_T2_PRED_K=k, DW_T2_B='tab_true'))
                line('stage0', 'PkTbs%s' % k, r, i, dict(DW_T2_PRED='true', DW_T2_PRED_K=k, DW_T2_B='bstar'))
                line('stage0', 'TkTtab%s' % k, r, i, dict(DW_T2_PRED='true', DW_T2_B='tab_true', DW_T2_TAB_K=k))
elif sys.argv[1] == 'eval':
    f2 = json.load(open(sys.argv[2]))
    est = dict(DW_T2_KAPPA=f2['kappa'], DW_T2_CAL=f2['cal'])
    for i in range(2601, 2793):
        for r in RHOS:
            line('eval', 'Etab', r, i, dict(DW_T2_PRED='est', DW_T2_B='tab_est', **est))
            line('eval', 'Ebs', r, i, dict(DW_T2_PRED='est', DW_T2_B='bstar', **est))
            line('eval', 'EpTtab', r, i, dict(DW_T2_PRED='est', DW_T2_B='tab_true', **est))
            line('eval', 'Stab', r, i, dict(DW_T2_PRED='sample', DW_T2_B='tab_sample', **est))
            line('eval', 'Ttab', r, i, dict(DW_T2_PRED='true', DW_T2_B='tab_true', **est))
            line('eval', 'Tbs', r, i, dict(DW_T2_PRED='true', DW_T2_B='bstar', **est))
