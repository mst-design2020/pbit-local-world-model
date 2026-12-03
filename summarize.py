# Prints the result tables of the README from the saved results/ (no training, a few seconds).
# 保存した results/ から README の表を出す（学び直しなし、数秒）。
import json, glob, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
RUNS = [('big', 'single p-bit net (one conditional RBM)'), ('chain', 'chain of small nets, K=20'),
        ('chain2', 'chain, K=0 (exact limit), 4 rooms x 20k steps'), ('chain3', 'chain, K=100 (real time average), 4 rooms x 20k steps')]
for run, title in RUNS:
    print(f'\n## {run}: {title}')
    for n in [8, 16, 32]:
        fs = sorted(glob.glob(f'{D}/{run}/seed*_n{n}.json'))
        if not fs: continue
        ok, tot, acc = {}, {}, {}
        for f in fs:
            r = json.load(open(f))
            for k, v in r['methods'].items():
                ok[k] = ok.get(k, 0) + sum(x['ok'] for x in v); tot[k] = tot.get(k, 0) + len(v)
            aa = r['all_acc'] if isinstance(r['all_acc'], dict) else {'chain': r['all_acc']}
            for k, v in aa.items(): acc.setdefault(k, []).append(v)
        sol = '  '.join(f'{k} {ok[k]}/{tot[k]} ({100 * ok[k] / tot[k]:.1f}%)' for k in sorted(ok))
        a = '  '.join(f'{k} {100 * min(v):.2f}-{100 * max(v):.2f}%' for k, v in sorted(acc.items()))
        print(f'{n}x{n}: solved {sol}\n        one-step accuracy {a}')
print('\n## true table (planner ceiling)')
for n in [8, 16, 32]:
    fs = sorted(glob.glob(f'{D}/true/seed*_n{n}.json'))
    if fs: print(f'{n}x{n}:', sum(json.load(open(f))['ok'] for f in fs), '/', sum(json.load(open(f))['N'] for f in fs))
