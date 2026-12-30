"""EX2 (plan v9) job lists. Each output line: <outfile> <rho> <seed> <method> <ENV=VAL,...>; run by run_ex2_jobs.sh.
  std     b fixed at b* (DW_S=0), records each cue on the selection seeds -> frozen mean/SD per (cue, h)
  coarse  coarse grid: m in {0,2,...,10}, s in {-2,...,2}, h in {10,30,100} (no h for cue B), seeds 2001-2024
  fine    around the coarse top points (see below), seeds 2001-2048
  power   frozen D_A, b*, table on the power seeds 2049-2096, all 8 evaluation rho
  eval    all arms on the evaluation seeds 2101 .. 2100+N
All numbers come from the plan; b* comes from results/dw/ex2/stage0_summary.json."""
import json, math, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/dw/ex2')
RHOS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
HS = [10, 30, 100]
CAP, WARM = 300, 30
mode = sys.argv[1]
s0 = json.load(open(ROOT + '/stage0_summary.json'))
bstar = int(s0['bstar_all48'])
base = dict(DW_HLONG_CAP=CAP, DW_WARM=WARM, DW_BSTAR=bstar, DW_SHADOW=1024)


def combos():
    for cue in 'ABCD':
        for h in (HS if cue != 'B' else [HS[0]]):
            yield cue, h


def line(out, r, i, env):
    e = dict(base); e.update(env)
    return '%s %g %d WGD1024g %s' % (out, r, i, ','.join('%s=%s' % kv for kv in e.items()))


if mode == 'std':
    for cue, h in combos():
        for r in RHOS:
            for i in range(2001, 2049):
                print(line('%s/stage1/std/%s_h%d_r%g_i%d.json' % (ROOT, cue, h, r, i), r, i,
                           dict(DW_CUE=cue, DW_H=h, DW_M=math.log2(bstar), DW_S=0, DW_MU=0, DW_SD=1)))
elif mode == 'coarse':
    z = json.load(open(ROOT + '/stage1/std_summary.json'))
    for cue, h in combos():
        mu, sd = z['%s_h%d' % (cue, h)]
        for m in range(0, 11, 2):
            for s in range(-2, 3):
                for r in RHOS:
                    for i in range(2001, 2025):
                        print(line('%s/stage1/coarse/%s_h%d_m%d_s%d_r%g_i%d.json' % (ROOT, cue, h, m, s, r, i), r, i,
                                   dict(DW_CUE=cue, DW_H=h, DW_M=m, DW_S=s, DW_MU=mu, DW_SD=sd)))
elif mode == 'fine':
    # top TOP (m, s) per cue at the coarse-best h, each with its 3x3 neighbours at +-0.5; duplicates run once
    z = json.load(open(ROOT + '/stage1/std_summary.json'))
    c = json.load(open(ROOT + '/stage1/coarse_summary.json'))
    top = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    for cue, b in sorted(c['best'].items()):
        h = b['h']; mu, sd = z['%s_h%d' % (cue, h)]
        pts = sorted({(m0 + dm, s0 + ds) for m0, s0, _ in b['top'][:top] for dm in (-0.5, 0, 0.5) for ds in (-0.5, 0, 0.5)})
        for m, sl in pts:
            if not 0 <= m <= 10:
                continue
            for r in RHOS:
                for i in range(2001, 2049):
                    print(line('%s/stage1/fine/%s_h%d_m%g_s%g_r%g_i%d.json' % (ROOT, cue, h, m, sl, r, i), r, i,
                               dict(DW_CUE=cue, DW_H=h, DW_M=m, DW_S=sl, DW_MU=mu, DW_SD=sd)))
elif mode in ('power', 'eval'):
    # frozen arms from results/dw/ex2/frozen.json; power: D_A, b*, table on seeds 2049-2096;
    # eval: all arms on seeds 2101 .. 2100 + N (N = argv[2], fixed before registration)
    fz = json.load(open(ROOT + '/frozen.json'))
    ER = [float(r) for r in fz['table']]
    bs = int(fz['bstar'])

    def fixed(b):
        return ('WG1024g', {}) if b >= 1024 else ('WGw1024g', dict(DW_WIN=b))
    if mode == 'power':
        arms, seeds = ['D_A', 'bstar', 'table'], range(2049, 2097)
    else:
        arms = ['D_A', 'D_B', 'D_C', 'D_D', 'table', 'bstar', 'G1024', 'Gw', 'BoB']
        seeds = range(2101, 2101 + int(sys.argv[2]))
    for r in ER:
        for i in seeds:
            for arm in arms:
                env = dict(DW_SHADOW=1024)
                if arm.startswith('D_'):
                    meth = 'WGD1024g'
                    env.update(DW_HLONG_CAP=fz['DW_HLONG_CAP'], DW_WARM=fz['DW_WARM'], DW_BSTAR=bs)
                    env.update({k: v for k, v in fz['rules'][arm].items() if k.startswith('DW_')})
                elif arm == 'BoB':
                    meth = 'WGD1024g'; env.update(DW_CUE='BOB', DW_T=1000)
                else:
                    b = {'bstar': bs, 'table': fz['table']['%g' % r], 'G1024': 1024, 'Gw': 16}[arm]
                    meth, e2 = fixed(b); env.update(e2)
                out = '%s/%s/%s_r%g_i%d.json' % (ROOT, mode, arm, r, i)
                print('%s %g %d %s %s' % (out, r, i, meth, ','.join('%s=%s' % kv for kv in env.items())))
else:
    sys.exit('unknown mode')
