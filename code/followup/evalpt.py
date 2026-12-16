# 2段目の測り直し：学んだネットワークはそのまま（step2/rbm_seed*.npz）、答える時だけ「何本かを違う温度で揺らして入れ替える」に変える
# 温度の並び [1, .8, .65, .5, .4, .3, .2] は開発用の部屋0で手で決めた数（部屋1〜3では変えない）
import sys, json, numpy as np
seed=int(sys.argv[1]); sys.argv=[sys.argv[0]]
from anydir import *; from pt import run_pt
BETAS=[1,.8,.65,.5,.4,.3,.2]
cfg=dict(CFG); cfg.update(slip=0.25)
rng=np.random.default_rng(seed+7); d=np.load(f'step2/rbm_seed{seed}.npz'); net=AnyRBM(d['Wv'].shape[1],rng,'data',True,'mf'); net.P={k:d[k] for k in d}
tr=np.random.default_rng(seed+10**6); truth=truth_counts(cfg,tr)
test_rooms=[make_room(cfg,tr) for _ in range(cfg['test_rooms'])]
Wt,Vt=map(np.concatenate,zip(*[make_xy(r,tr,cfg['test_steps']) for r in test_rooms]))
old=json.load(open(f'step2/seed{seed}.json')); out={}
for q,free in QUERIES.items():
    clamp=[g for g in range(NG) if g not in free]
    J,acc=run_pt(net,Wt,Vt,free,cfg['sweeps'],cfg['burn'],BETAS,free)
    out[q]=dict(rbm_pt=evaluate(J,truth[q],Wt,Vt,free,clamp,cfg['min_count']),swap=list(map(float,acc)),**old['q'][q])
    print(seed,q,{k:round(v['tv'],4) for k,v in out[q].items() if isinstance(v,dict)},flush=True)
json.dump(out,open(f'step2/pt_seed{seed}.json','w'),ensure_ascii=False,indent=1)
