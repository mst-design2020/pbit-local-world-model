import sys, itertools, numpy as np
d=sys.argv[1]; sys.argv=[sys.argv[0]]
from tama import *
cfg=dict(CFG); rng=np.random.default_rng(3)
G,names=layout(3); NG=len(G); OFF=np.concatenate([[0],np.cumsum(G)])
P=np.load(f'{d}/pbit_seed0.npz'); net=AnyNet(G,27,P['Wv'].shape[1],rng); net.P={k:P[k] for k in P}
tr=np.random.default_rng(10**6+0); rows=[]
room=BigRoom(8,tr); w=World(room,cfg,tr); X=w.rollout(1500)
for (balls,a,b2) in X:
    if a==0: continue
    rows.append((balls,a,b2))
rows=rows[:400]
Wt,Vt=encode(room,rows,G)
tgt=[2]; F=np.zeros((len(rows),NG),bool)
for k in range(2,6): F[:,1+6*2+k]=True
targets=[1+6*2+k for k in range(2,6)]
T=[true_dist(w,b,a,[0,1],[outcome(room,*b[j],*b2[j]) for j in [0,1]],tgt) for b,a,b2 in rows]
hc=Wt@net.P['Ww']+net.P['bh']; vb=Wt@net.P['B']+net.P['bv']; E=[]; keys=list(itertools.product(range(3),repeat=4))
for c in keys:
    V=Vt.copy()
    for g,v in zip(targets,c): V[:,OFF[g]:OFF[g+1]]=np.eye(3)[v]
    E.append((V*vb).sum(1)+0.5*np.einsum('ij,jk,ik->i',V,net.P['L'],V)+np.logaddexp(0,hc+V@net.P['Wv']).sum(1))
Pex=softmax(np.array(E).T)
ex=[tv({keys[j]:Pex[i,j] for j in range(81)},T[i]) for i in range(len(rows))]
S=net.sample_pt(Wt,Vt,F,cfg,targets)
print('k=2 exact model',np.mean(ex),'sampled',np.mean([tv(S[i],T[i]) for i in range(len(rows))]))
# how much does correlation matter: truth vs independent-slip using true marginal of day
