import sys, json, numpy as np
sys.path.insert(0, '/tmp/pbitrepo/code/followup6')
import s18
rec = []
_r = s18.rates
def rates(w, B, u_min, active):
    u = _r(w, B, u_min, active)
    wa = np.maximum(w[active], 0); N = len(wa)
    rec.append(((wa > 0).mean(), (u[active] >= 0.999).mean()))
    return u
s18.rates = rates
size, mp, kind, ag, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
cfg, P = s18.setup(size, None)
s18.run_map(size, mp, out, cfg, P, lambda nm: nm.startswith(ag), [kind])
a = np.array(rec)
print(json.dumps(dict(agent=ag, kind=kind, calls=len(a), frac_pos_mean=float(a[:,0].mean()), frac_pos_median=float(np.median(a[:,0])),
      frac_at_cap_mean=float(a[:,1].mean()), frac_pos_le_beta=float((a[:,0] < 0.0625).mean()))))
