import sys,time,numpy as np; sys.path.insert(0,'code/phys')
import p1world as pw, p1chip as pc, p1gen as pg
P=dict(pw.DEFAULTS); P['regimes']={'r':dict(obs_per_tauw=10,sigma=0.1)}
lams=np.array([1e-2,1e-3,1e-4])
for seed in [1,2]:
    W=pw.World(seed,P); S=W.simulate(600,'r',np.random.default_rng(1000+seed)); b=60
    f=pw.run_filters(W,S,(1e-3,)); mM=f['CEIL_M'][1e-3][b:].mean(); G=f['FLOOR'][1e-3][b:].mean()-mM
    L=np.array([np.log(W.coarse_lik(y,S['sigma'])+1e-300) for y in S['y']]); L=L-L.max(1,keepdims=True)
    h0=pc.base_field(W.F); s0=np.zeros(W.M,np.int64); s0[np.argmax(W.pi_c)]=1
    for tbf in [1.0, 0.03]:
        e=pw.run_expf(W,S,tbf*W.tau_w,S['tau_obs'])[1e-3][b:].mean()
        print(f'seed{seed} tau_b={tbf}tau_w  EXPF(inf speed) D/G={(e-mM)/G:.2f}  G={G:.2f}')
        for A,B in [(7,0),(10,4),(12,9)]:
            g=pg.censored(h0,A,B,2); tau1=1/g['lam'][0]
            line=[]
            for Pi in [0.01,0.1,1,10]:
                r=tau1/(Pi*W.tau_w); t0=time.time()
                los,zero,non,fl=pc.run_chip(h0,A,B,r,tbf*W.tau_w,S['tau_obs'],S['t'],L,S['cells'],lams,W.pi_c,32,seed,s0)
                line.append(f'Pi{Pi}:{(los[1,b:].mean()-mM)/G:.2f}(z{zero[b:].mean():.2f},{time.time()-t0:.1f}s)')
            print(f'  A{A} B{B} tau1={tau1:.3g} l3/l2={g["lam"][1]/g["lam"][0]:.2f} off1={1-g["mass_by_n"][1]:.3f} ',' '.join(line),flush=True)
