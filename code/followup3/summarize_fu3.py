# 続き3の表（段3）を結果のJSONから作る。差の95%区間は問い単位のブートストラップ（同じ問いの10回はまとめて1つとして引く）
import json, glob, os, sys, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/followup3')
rng = np.random.default_rng(0)
for tag in ('fix', 'hold'):
    for n in (16, 24, 32):
        meds = []
        for f in sorted(glob.glob(os.path.join(D, f'*{tag}*_n{n}_r*/result.json'))):
            for r, o in json.load(open(f))['rooms'].items():
                a = np.array(o['per_problem']['local']); b = np.array(o['per_problem']['vi_disc']); d = a - b
                bs = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(5000)]
                lo, hi = np.percentile(bs, [2.5, 97.5]) * 100
                meds.append(o['ticks_median'])
                print(f"{tag} {n}x{n} room {r}: {a.mean():.3f}/{b.mean():.3f} {100*d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}] agree {o['agree_mean']:.3f} median {o['ticks_median']:.0f} stopped {o['stopped_frac']:.0%} vi_iters {o['vi_iters_mean']:.0f}")
        if meds: print(f"{tag} {n}x{n} median of medians {np.median(meds):.0f}")
