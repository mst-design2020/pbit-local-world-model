"""T1: check that the DW_RHO_HAT option leaves outputs bit-identical when unset or set to the true rho.
Re-runs the given EX2 evaluation jobs (argv: lines of /tmp/eval.txt style job file + selectors) without DW_RHO_HAT and
with DW_RHO_HAT=rho, and compares with the stored EX2 output (ignoring run time 'sec' and the new key 'rho_hat').
Usage: test_t1_identity.py JOBFILE OUTFILE_SUBSTRING [...]; writes results/dw/t1/identity_test.json."""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
jobs = [l.split() for l in open(sys.argv[1])]
res = []


def strip(d):
    d = dict(d); d.pop('rho_hat', None)
    for m in d['methods'].values():
        m.pop('sec', None)
    return d


for key in sys.argv[2:]:
    out, r, i, meth, env = next(j for j in jobs if key in j[0])
    base = dict(os.environ, **dict(kv.split('=', 1) for kv in env.split(',')))
    base.pop('DW_RHO_HAT', None)
    ref = strip(json.load(open(out)))
    row = dict(job=os.path.basename(out), rho=float(r), seed=int(i), method=meth)
    for tag, extra in (('unset', {}), ('rho_hat_eq_rho', {'DW_RHO_HAT': r})):
        tmp = tempfile.mktemp(suffix='.json')
        subprocess.run(['python3', 'dw2run_fast.py', '8', '1.2', 'mid', r, i, tmp, meth, '1000'], cwd=HERE,
                       env=dict(base, **extra), check=True)
        row[tag] = strip(json.load(open(tmp))) == ref
        os.remove(tmp)
    res.append(row); print(row)
os.makedirs(HERE + '/../../results/dw/t1', exist_ok=True)
json.dump(dict(all_identical=all(r['unset'] and r['rho_hat_eq_rho'] for r in res), runs=res),
          open(HERE + '/../../results/dw/t1/identity_test.json', 'w'), indent=1)
