"""T2a: checks before stage 0 (plan plans/dw/t2/PLAN_T2a_v1.md).
1. Existing arms are unchanged by the T2 code: re-run stored EX2 evaluation jobs (no DW_T2_* set) and compare with
   the stored outputs (ignoring 'sec').
2. The T2 arm reproduces the EX2 reference arms when it uses the true rate: WGT1024g with DW_T2_PRED=true and
   DW_T2_B=bstar must give the same regret / log loss / Brier as the stored EX2 'bstar' output, and DW_T2_B=tab_true
   the same as the stored EX2 'table' output.
Usage: test_t2_identity.py JOBFILE KEY [KEY ...]   (KEY selects stored EX2 outputs, e.g. bstar_r0.03_i2101)
Writes results/dw/t2/identity_test.json."""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
jobs = [l.split() for l in open(sys.argv[1])]
res = []
CMP = ('Rmean', 'R2', 'brier', 'logloss', 'entropy', 'switch', 'uniq_obs')


def strip(d):
    d = dict(d); d.pop('rho_hat', None)          # key added in T1 (absent from stored EX2 outputs)
    for m in d['methods'].values():
        m.pop('sec', None)
    return d


def run(r, i, meth, env):
    tmp = tempfile.mktemp(suffix='.json')
    e = {k: v for k, v in os.environ.items() if not k.startswith('DW_')}
    e.update(env)
    subprocess.run(['python3', 'dw2run_fast.py', '8', '1.2', 'mid', r, i, tmp, meth, '1000'], cwd=HERE, env=e, check=True)
    d = json.load(open(tmp)); os.remove(tmp)
    return d


for key in sys.argv[2:]:
    out, r, i, meth, env = next(j for j in jobs if key in j[0])
    envd = dict(kv.split('=', 1) for kv in env.split(',')) if env != '-' else {}
    ref = json.load(open(out))
    row = dict(job=os.path.basename(out), rho=float(r), seed=int(i), method=meth)
    row['unchanged'] = strip(run(r, i, meth, envd)) == strip(ref)
    arm = os.path.basename(out).split('_r')[0]
    if arm in ('bstar', 'table'):
        t2 = run(r, i, 'WGT1024g', dict(envd, DW_T2_PRED='true', DW_T2_B='bstar' if arm == 'bstar' else 'tab_true'))
        a = list(t2['methods'].values())[0]; b = list(ref['methods'].values())[0]
        row['t2_matches_' + arm] = all(a[c] == b[c] for c in CMP)
    res.append(row); print(row)

os.makedirs(os.path.join(HERE, '..', '..', 'results', 'dw', 't2'), exist_ok=True)
json.dump(dict(rows=res, all_ok=all(all(v for k, v in r.items() if k in ('unchanged',) or k.startswith('t2_')) for r in res)),
          open(os.path.join(HERE, '..', '..', 'results', 'dw', 't2', 'identity_test.json'), 'w'), indent=1)
