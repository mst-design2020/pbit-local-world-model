"""Replay analysis: PFX health (replicate agreement, tails, R vs 2R) and accuracy of beliefs vs the PFX reference."""
import json, glob, os, sys
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'dw', 's2', 'replay')
rows = []
for f in sorted(glob.glob(os.path.join(D, 'rp_*.json'))):
    j = json.load(open(f)); z = np.load(f.replace('.json', '.npz'))
    R = j['R']; reps = [z['PFX%d_%d' % (R, k)] for k in range(j['nrep'])]; big = [z['PFX%d_%d' % (2 * R, k)] for k in range(2)]
    P = np.array(reps)                                         # (nrep, T, E)
    nrep = len(reps)
    pair = [np.abs(P[a] - P[b]) for a in range(nrep) for b in range(a + 1, nrep)]
    dif = np.mean(pair, 0)                                     # (T, E) mean |rep diff|
    ref = np.mean(reps + big, 0)                               # pooled reference
    var1 = P.var(0, ddof=1)                                    # per-(t,e) replicate variance at R
    se_ref = np.sqrt(var1 / (nrep + 4))                        # 2R counts as 2 replicates
    r2r = np.abs(np.mean(big, 0) - P.mean(0)).mean()
    noise_r2r = np.sqrt(var1 / nrep + var1 / 2 / 2).mean()     # expected |mean diff| scale (sd)
    out = dict(rho=j['rho'], inst=j['inst'], mad=float(dif.mean()), p95=float(np.percentile(dif.mean(0), 95)),
               r2r=float(r2r), r2r_noise=float(noise_r2r), se_ref=float(se_ref.mean()),
               frozen=np.mean([v['frozen'] for v in j['pf'].values()]), uniq_now=np.mean([v['uniq_now'] for v in j['pf'].values()]),
               uniq_x0=np.mean([v['uniq_x0'] for v in j['pf'].values()]), ess=np.mean([v['ess'] for v in j['pf'].values()]))
    xs = z['xs']
    for m in ('FF', 'FFmf', 'WG1', 'WG16', 'WG64'):
        e = np.abs(z[m] - ref)
        # debias: E|a-ref| includes reference noise; report raw and (raw^2 - se^2)^+ ^0.5 per element on rms scale
        out['err_' + m] = float(e.mean())
        out['rms_' + m] = float(np.sqrt(max(np.mean(e ** 2) - np.mean(se_ref ** 2), 0)))
        out['brier_' + m] = float(((z[m] - xs) ** 2).mean())
    out['brier_PFXref'] = float(((ref - xs) ** 2).mean())
    rows.append(out)
keys = ['rho', 'inst', 'mad', 'p95', 'r2r', 'r2r_noise', 'se_ref', 'frozen', 'uniq_x0', 'ess', 'err_FF', 'err_FFmf', 'err_WG1', 'err_WG16', 'err_WG64', 'rms_FF', 'rms_WG16', 'brier_FF', 'brier_WG16', 'brier_PFXref']
print(' '.join('%8s' % k[:8] for k in keys))
for r in sorted(rows, key=lambda r: (r['rho'], r['inst'])):
    print(' '.join(('%8.4f' % r[k]) if isinstance(r[k], float) else '%8s' % r[k] for k in keys))
json.dump(rows, open(os.path.join(D, 'summary_replay.json'), 'w'), indent=1)
