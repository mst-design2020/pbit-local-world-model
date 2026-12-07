import numpy as np
from tama import *
rng=np.random.default_rng(0); G,_=layout(2); cfg=dict(CFG); cfg['NB']=2
room=BigRoom(8,rng); w=World(room,cfg,rng); W,V=encode(room,w.rollout(30),G)
net=AnyNet(G,W.shape[1],8,rng)
for k in net.P: net.P[k]=rng.normal(0,.3,net.P[k].shape)
net.P['L']=(net.P['L']+net.P['L'].T)/2*net.Lmask
def pll():
    P=net.P; hc=W@P['Ww']+P['bh']; vb=W@P['B']+P['bv']; tot=0
    for gi in range(net.NG):
        sl=net.sl(gi); F=[]
        for j in range(G[gi]):
            Vj=V.copy(); Vj[:,sl]=0; Vj[:,net.OFF[gi]+j]=1
            F.append((Vj*vb).sum(1)+0.5*np.einsum('ij,jk,ik->i',Vj,P['L'],Vj)+np.logaddexp(0,hc+Vj@P['Wv']).sum(1))
        F=np.array(F).T; tot+=(F[np.arange(len(V)),V[:,sl].argmax(1)]-np.log(np.exp(F).sum(1))).mean()
    return tot/net.NG
g=net.grad_pl(W,V)
for k,idx in [('Wv',(3,2)),('Ww',(1,1)),('B',(2,5)),('bv',(4,)),('bh',(3,)),('L',(2,10))]:
    e=1e-5; net.P[k][idx]+=e
    if k=='L': net.P['L'][idx[::-1]]+=e
    a=pll(); net.P[k][idx]-=2*e
    if k=='L': net.P['L'][idx[::-1]]-=2*e
    b=pll(); net.P[k][idx]+=e
    if k=='L': net.P['L'][idx[::-1]]+=e
    num=(a-b)/(2*e); an=g[k][idx]*(2 if k=='L' else 1)
    print(k,round(num,6),round(an,6))
