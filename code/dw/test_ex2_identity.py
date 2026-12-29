"""Identity tests for the EX2 rule arm (run before freezing the code).
For rho in {0.003, 0.1} and seed 2001, T = 1000: the rule arm WGD with b fixed (DW_S=0, DW_M=log2 b, DW_WARM=0,
DW_BSTAR=b) must equal WG1024g for b = 1024 and WGw1024g with DW_WIN=16 for b = 16, on Rmean, R2, brier, logloss,
entropy, switch, uniq_obs and ops. Writes results/dw/ex2/identity_test.json; exits non-zero on any difference."""
import json, os, subprocess, sys, tempfile
H = os.path.dirname(os.path.abspath(__file__)); OUT = H + '/../../results/dw/ex2/identity_test.json'
KEYS = ('Rmean', 'R2', 'brier', 'logloss', 'entropy', 'switch', 'uniq_obs', 'ops')
base = dict(DW_CUE='A', DW_H='10', DW_HLONG_CAP='300', DW_S='0', DW_MU='0', DW_SD='1', DW_WARM='0', DW_SHADOW='1024')


def run(meth, env, rho):
    f = tempfile.mktemp(suffix='.json')
    subprocess.run([sys.executable, H + '/dw2run_fast.py', '8', '1.2', 'mid', str(rho), '2001', f, meth, '1000'],
                   env={**os.environ, **env}, check=True, stdout=subprocess.DEVNULL)
    m = list(json.load(open(f))['methods'].values())[0]; os.remove(f); return m


res, ok = [], True
for rho in (0.003, 0.1):
    for b, meth, env in ((1024, 'WG1024g', dict(DW_SHADOW='1024')), (16, 'WGw1024g', dict(DW_WIN='16', DW_SHADOW='1024'))):
        d = run('WGD1024g', dict(base, DW_M=str(b.bit_length() - 1), DW_BSTAR=str(b)), rho); r = run(meth, env, rho)
        diff = [k for k in KEYS if d.get(k) != r.get(k)]
        res.append(dict(rho=rho, b=b, reference=meth, seed=2001, T=1000, differing=diff)); ok &= not diff
json.dump(dict(passed=bool(ok), runs=res), open(OUT, 'w'), indent=1)
print('passed' if ok else 'FAILED', res); sys.exit(0 if ok else 1)
