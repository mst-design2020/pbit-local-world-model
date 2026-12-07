import sys, numpy as np
d=sys.argv[1]; sys.argv=[sys.argv[0]]
from tama import *
cfg=dict(CFG); rng=np.random.default_rng(3)
G,names=layout(3); NG=len(G)
P=np.load(f'{d}/pbit_seed0.npz'); net=AnyNet(G,27,P['Wv'].shape[1],rng); net.P={k:P[k] for k in P}
tr=np.random.default_rng(10**6); room=BigRoom(8,tr); w=World(room,cfg,tr)
rows=[r for r in w.rollout(800) if r[1]!=0][:300]
Wt,Vt=encode(room,rows,G); F=np.zeros((len(rows),NG),bool)
targets=[1+6*b+k for b in range(3) for k in range(2,6)]; F[:,targets]=True
T=[true_dist(w,b,a,[],[],[0,1,2]) for b,a,b2 in rows]
for sw in [3000]:
    c=dict(cfg); c['sweeps']=sw
    S=net.sample_pt(Wt,Vt,F,c,targets); print(sw,np.mean([tv(S[i],T[i]) for i in range(len(rows))]))
# product of per-ball exact? 
