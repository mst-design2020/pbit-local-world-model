"""s17 size test 2 (plan_size2.md): python analyze_size2.py DIR16 DIRSIZE. Problems 1-6 of rooms 4-6, repeat 0, none/block, D=8n, B1C1.
At 16x16 the 'fixed' eps=0.1 rule is the same rule as eps=0.1 (its threshold is the 16x16 one)."""
import sys, os, json, glob, numpy as np
AG = ['cur_B1C1_D8', 'e01_q_B1C1_D8', 'e01fix_q_B1C1_D8', 'res_q_B1C1_D8', 'res_qb_B1C1_D8']; FLOOR = 0.000095
CAP = {16: 4096, 24: 9216, 32: 16384}
def load(size, D):
    rows = {}
    for f in glob.glob(os.path.join(D, f'n{size}_r*', '*', 'q[1-6]_rep0_*.json')):
        r = int(f.split(f'n{size}_r')[1].split('/')[0]); kind = f.split('/')[-2]; q, rep, ag = os.path.basename(f)[:-5].split('_', 2)
        if kind not in ('none', 'block') or r not in (4, 5, 6): continue
        if size == 16 and ag == 'e01_q_B1C1_D8': agl = [ag, 'e01fix_q_B1C1_D8']
        elif ag in AG: agl = [ag]
        else: continue
        e = json.load(open(f)); lg = e['log']; k0 = e['change']['step']
        ff = next((i for i, x in enumerate(lg) if i >= k0 and x['flag'] > 0), None)
        for a in agl:
            rows[(r, q, kind, a)] = dict(pre=float(np.mean([x['err'] for x in lg[:k0]])), f0=lg[ff]['err'] if ff is not None else np.nan,
                                         warm=e['warm_ticks'], tt=e['ticks_total'], dl=e['deadline_frac'])
    return rows
res = {}
for size, D in ((16, sys.argv[1]), (24, sys.argv[2]), (32, sys.argv[2])):
    rows = load(size, D); res[size] = rows
    print(f'== {size}x{size}  problems {len(set(k[:2] for k in rows))}')
    for ag in AG:
        R = [v for k, v in rows.items() if k[3] == ag]; P = [v for k, v in rows.items() if k[3] == ag and k[2] == 'block']
        if not R: continue
        W = sorted(set((k[0], k[1], v['warm']) for k, v in rows.items() if k[3] == ag))
        print(f'{ag:17s} n={len(R):2d} warm median {np.median([w[2] for w in W]):6.0f} (cap hit {np.mean([w[2] >= CAP[size] for w in W]):.2f}) '
              f'total {np.mean([x["tt"] for x in R]):6.0f} err_before {np.mean([x["pre"] for x in R]):.5f} block flag {np.nanmean([x["f0"] for x in P]):.5f} cut {np.mean([x["dl"] for x in R]):.3f}')
print('\n== judgement lines (plan_size2.md)')
w16 = np.median([v['warm'] for k, v in res[16].items() if k[3] == 'res_q_B1C1_D8' and k[2] == 'none'])
w32 = [v['warm'] for k, v in res[32].items() if k[3] == 'res_q_B1C1_D8' and k[2] == 'none']
print(f'1 warm-up res_q 32 / 16 = {np.median(w32):.0f} / {w16:.0f} = {np.median(w32) / w16:.2f} (line <= 2)')
for size in (24, 32):
    rows = res[size]
    for b in ('e01_q_B1C1_D8', 'e01fix_q_B1C1_D8'):
        x = np.array([(v['pre'], rows[k[:3] + (b,)]['pre']) for k, v in rows.items() if k[3] == 'res_q_B1C1_D8' and k[:3] + (b,) in rows and rows[k[:3] + (b,)]['pre'] > FLOOR])
        t = np.array([(v['tt'], rows[k[:3] + (b,)]['tt']) for k, v in rows.items() if k[3] == 'res_q_B1C1_D8' and k[:3] + (b,) in rows])
        print(f'2 {size} res_q / {b}: err {x[:, 0].mean() / x[:, 1].mean():.2f} (<=1.25, n={len(x)}, res better in {np.mean(x[:, 0] < x[:, 1]):.2f}), ticks {t[:, 0].mean() / t[:, 1].mean():.2f} (<=1.0)')
W = [v['warm'] for k, v in res[32].items() if k[3] == 'res_q_B1C1_D8' and k[2] == 'none']
print(f'3 32 res_q stops by itself (warm < cap): {np.mean(np.array(W) < CAP[32]):.2f} (>=0.9); cut steps {np.mean([v["dl"] for k, v in res[32].items() if k[3] == "res_q_B1C1_D8"]):.3f} (<=0.05)')
rows = res[32]
x = np.array([(v['f0'], rows[k[:3] + ('cur_B1C1_D8',)]['f0']) for k, v in rows.items() if k[3] == 'res_qb_B1C1_D8' and k[2] == 'block' and k[:3] + ('cur_B1C1_D8',) in rows])
x = x[~np.isnan(x).any(1)]
print(f'4 32 block flag step res_qb / cur: {x[:, 0].mean():.5f} / {x[:, 1].mean():.5f} = {x[:, 0].mean() / x[:, 1].mean():.2f} (<=1, n={len(x)})')
