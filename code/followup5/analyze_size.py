"""s17 size test summary (12-11): python analyze_size.py DIR16 DIRSIZE
Problems 1-2 of rooms 4-6, repeat 0, kinds none/block, agents cur / e01_q / res_q (B1C1, D=8n). 16x16 rows come from the main run."""
import sys, os, json, glob, numpy as np
AG = ['cur_B1C1_D8', 'e01_q_B1C1_D8', 'res_q_B1C1_D8']
for size, D in ((16, sys.argv[1]), (24, sys.argv[2]), (32, sys.argv[2])):
    rows = {}
    for f in glob.glob(os.path.join(D, f'n{size}_r*', '*', 'q[12]_rep0_*.json')):
        r = int(f.split(f'n{size}_r')[1].split('/')[0]); kind = f.split('/')[-2]; q, rep, ag = os.path.basename(f)[:-5].split('_', 2)
        if ag not in AG or kind not in ('none', 'block'): continue
        e = json.load(open(f)); lg = e['log']; k0 = e['change']['step']
        ff = next((i for i, x in enumerate(lg) if i >= k0 and x['flag'] > 0), None)
        rows[(r, q, kind, ag)] = dict(pre=np.mean([x['err'] for x in lg[:k0]]), f0=lg[ff]['err'] if ff is not None else np.nan,
                                      warm=e['warm_ticks'], tt=e['ticks_total'], dl=e['deadline_frac'], wcap=None)
    print(f'== {size}x{size}  (problems: {len(set(k[:2] for k in rows))})')
    for ag in AG:
        R = [v for k, v in rows.items() if k[3] == ag]
        if not R: continue
        P = [v for k, v in rows.items() if k[3] == ag and k[2] == 'block']
        print(f'{ag:15s} n={len(R):2d} warm median {np.median([x["warm"] for x in R]):6.0f} total {np.mean([x["tt"] for x in R]):6.0f} '
              f'err_before {np.mean([x["pre"] for x in R]):.5f}  block flag step {np.nanmean([x["f0"] for x in P]):.5f}  deadline-cut steps {np.mean([x["dl"] for x in R]):.3f}')
    for a, b in (('res_q_B1C1_D8', 'cur_B1C1_D8'), ('res_q_B1C1_D8', 'e01_q_B1C1_D8')):
        x = np.array([(v['pre'], rows[k[:3] + (b,)]['pre'], v['tt'], rows[k[:3] + (b,)]['tt']) for k, v in rows.items() if k[3] == a and k[:3] + (b,) in rows])
        if len(x): print(f'  {a} / {b}: err before {x[:, 0].mean() / x[:, 1].mean():.2f}, ticks {x[:, 2].mean() / x[:, 3].mean():.2f}, A better in {np.mean(x[:, 0] < x[:, 1]):.2f} of {len(x)}')
