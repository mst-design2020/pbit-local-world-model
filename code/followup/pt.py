import numpy as np
from anydir import *
def energy(P, V, h, hc, vb, lateral=True):
    e = (V*vb).sum(1) + (h*hc).sum(1) + ((V@P['Wv'])*h).sum(1)
    if lateral: e = e + 0.5*np.einsum('ij,jk,ik->i', V, P['L'], V)
    return -e
def run_pt(net, W, V0, free, sweeps, burn, betas, want_joint):
    P=net.P; rng=net.rng; hc=W@P['Ww']+P['bh']; vb=W@P['B']+P['bv']; m=len(W)
    Vs=[net.mf_start(W,V0,free) if k==0 else net.mf_start(W,V0,free) for k in range(len(betas))]
    nj=int(np.prod([GROUPS[g] for g in want_joint])); J=0; n=0; acc=np.zeros(len(betas)-1)
    for t in range(sweeps):
        hs=[]
        for k,b in enumerate(betas):
            h,_,_=net._sweep(Vs[k],hc,vb,free,b)
            h=(rng.random((m,net.H))<sig(b*(hc+Vs[k]@P['Wv'])))*1.; hs.append(h)
        Es=[energy(P,Vs[k],hs[k],hc,vb) for k in range(len(betas))]
        for k in range(len(betas)-1):
            a=np.minimum(1,np.exp((betas[k]-betas[k+1])*(Es[k]-Es[k+1])))
            sw=rng.random(m)<a; acc[k]+=sw.mean()
            tmp=Vs[k][sw].copy(); Vs[k][sw]=Vs[k+1][sw]; Vs[k+1][sw]=tmp
            te=Es[k][sw].copy(); Es[k][sw]=Es[k+1][sw]; Es[k+1][sw]=te
        if t>=burn: J=J+np.eye(nj)[codes(Vs[0],want_joint)]; n+=1
    return J/n, acc/sweeps
