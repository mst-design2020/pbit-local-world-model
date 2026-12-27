"""Functional check: the Verilator simulation and the bit-accurate model agree on every state bit,
every accumulator and the cycle count, over several days with new fields each day.
usage: python check_equiv.py n F ndays k seed"""
import sys, subprocess, numpy as np
sys.path.insert(0, '.')
from pgmodel import Circuit
n, F, ndays, k, seed = map(int, sys.argv[1:6])
LS = int(sys.argv[6]) if len(sys.argv) > 6 else 4
S = int(sys.argv[7]) if len(sys.argv) > 7 else 1
binp = subprocess.check_output(['./build.sh', str(n), str(F), str(LS), str(S)], stderr=subprocess.DEVNULL).decode().split()[-1]
rs = np.random.RandomState(seed)
c = Circuit(n, F, LS, S); E = c.E
J = 1.2
seeds = rs.randint(1, 2 ** 32 - 1, E, dtype=np.int64)
x0 = (rs.random_sample(E) < 0.3).astype(int)
cmds = ['%d' % E, 'J ' + ' '.join(str(int(v) & 0xFFFFFFFF) for v in c.quant(J * np.arange(7)))]
c.set_J(J); c.set_seeds(seeds); c.set_state(x0)
cmds += ['SEED %d %d' % (e, seeds[e]) for e in range(E)] + ['S %d %d' % (e, x0[e]) for e in range(E)]
expect = []
for d in range(ndays):
    H = rs.normal(-3.4, 3.0, E)          # wide range, also exercises saturation
    hq = c.quant(H)
    cmds += ['H %d %d' % (e, int(hq[e]) & 0xFFFFFFFF) for e in range(E)] + ['CLR', 'RUN %d' % k, 'DUMP']
    c.set_h(H); c.clear_acc(); c.run(k)
    expect.append((c.cycles, c.s.copy(), c.acc.copy()))
out = subprocess.run([binp], input='\n'.join(cmds) + '\n', capture_output=True, text=True).stdout.split('\n')
ok, i = True, 0
for d in range(ndays):
    assert out[i].startswith('CYC'); cyc = int(out[i].split()[1]); i += 1
    rows = np.array([list(map(int, out[i + e].split())) for e in range(E)]); i += E
    s_ok = np.array_equal(rows[:, 0], expect[d][1]); a_ok = np.array_equal(rows[:, 1], expect[d][2])
    c_ok = cyc == expect[d][0]
    ok &= s_ok and a_ok and c_ok
    if not (s_ok and a_ok and c_ok):
        print('day', d, 'state', s_ok, 'acc', a_ok, 'cycles', cyc, expect[d][0])
print('n=%d F=%d LS=%d S=%d days=%d k=%d: %s, cycles per day %d (E=%d)' % (n, F, LS, S, ndays, k, 'ALL MATCH' if ok else 'MISMATCH', expect[0][0] if ndays else 0, E))
