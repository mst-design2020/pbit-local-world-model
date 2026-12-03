# fair_run.py の結果（results/fair）をまとめる：成功数、部屋ごとの成功率の平均、遠回りの割合（成功した問題の 手数÷最短手数 の平均）、1手の当たり、パラメータ数、時間。
import json, glob, os, sys, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'fair')
M = ['check_chain', 'wet_chain', 'check_mlpchain', 'wet_mlpchain', 'check_mlp81', 'wet_mlp81', 'check_mlp', 'wet_mlp', 'bfscheck_chain', 'bfscheck_mlp81']
for n in [8, 16, 32]:
    fs = sorted(glob.glob(f'{D}/seed*_n{n}.json'))
    if not fs: continue
    R = [json.load(open(f)) for f in fs]
    print(f'\n## {n}x{n}: {len(R)} rooms')
    for m in M:
        ok = sum(sum(r['ok'] for r in d['methods'][m]) for d in R); tot = sum(len(d['methods'][m]) for d in R)
        per = [np.mean([r['ok'] for r in d['methods'][m]]) for d in R]
        ratio = np.mean([r['steps'] / r['L'] for d in R for r in d['methods'][m] if r['ok']])
        print(f'{m:16s} {ok}/{tot} ({100 * ok / tot:.2f}%)  room-mean {100 * np.mean(per):.2f}%  min-room {100 * min(per):.0f}%  steps/shortest {ratio:.3f}')
    for k in ['chain', 'mlp', 'mlpchain', 'mlp81']:
        a = [d['all_acc'][k] for d in R]
        print(f'acc {k:9s} {100 * min(a):.2f}-{100 * max(a):.2f}%  params {R[0]["params"][k]}  train {np.mean([d["sec"][k] for d in R]):.0f}s')
    print('chain orders', sorted(set(tuple(d['order']) for d in R)), ' mlpchain orders', sorted(set(tuple(d['mlp_order']) for d in R)))
