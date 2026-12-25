import sys, json, numpy as np
sys.argv = sys.argv[:1]
import c2b
w = c2b.world('ChicagoSketch', 3000, 501)
beta = 1.0 / w['tbar']
out = []
for k in range(2):
    rs = np.random.default_rng(777 + k)
    R, ess, n, ok, _ = c2b.chain('G1', w, beta, rs, cap_units=300_000_000 // w['N'])
    out.append((R, ess))
c0 = np.cov(out[0][0][:, 1:].T); c1_ = np.cov(out[1][0][:, 1:].T)
print(json.dumps(dict(ess=[o[1] for o in out], err_G1_vs_G1=float(np.linalg.norm(c1_ - c0) / np.linalg.norm(c0)))))
