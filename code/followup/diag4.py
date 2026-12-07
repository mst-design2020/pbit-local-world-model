import sys, itertools, numpy as np
src=sys.argv[1]; sys.argv=[sys.argv[0]]
from anydir import *
cfg=dict(CFG); cfg.update(slip=0.25, truth_rooms=200, lateral=1, start='mf')
rng=np.random.default_rng(5)
d=np.load(src); net=AnyRBM(d['Wv'].shape[1],rng,'data',True,'mf'); net.P={k:d[k] for k in d}; P=net.P
tr=np.random.default_rng(10**6); truth=truth_counts(cfg,tr)
r=make_room(cfg,tr); Wt,Vt=make_xy(r,tr,3000)
for q in ['fwd','back']:
    free=QUERIES[q]; clamp=[g for g in range(NG) if g not in free]
    hc=Wt@P['Ww']+P['bh']; vb=Wt@P['B']+P['bv']; E=[]
    for vals in itertools.product(*[range(GROUPS[g]) for g in free]):
        V=Vt.copy()
        for g,v in zip(free,vals): V[:,OFF[g]:OFF[g+1]]=np.eye(GROUPS[g])[v]
        E.append((V*vb).sum(1)+0.5*np.einsum('ij,jk,ik->i',V,P['L'],V)+np.logaddexp(0,hc+V@P['Wv']).sum(1))
    Pex=softmax(np.array(E).T)
    _,J=net.run(Wt,Vt,free,200,20,want_joint=free)
    _,J2=net.run(Wt,Vt,free,2000,20,want_joint=free)
    for name,Pp in [('exact',Pex),('sample200',J),('sample2000',J2)]:
        print(q,name,evaluate(Pp,truth[q],Wt,Vt,free,clamp,20))
