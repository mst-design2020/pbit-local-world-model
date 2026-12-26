# usage: ts4_descriptive.py RESULTS_DIR (e.g. results/ts/ts4_main)
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json,glob,collections,numpy as np
from analyze_ts2 import tint
D=sys.argv[1]; data=collections.defaultdict(dict)
for f in glob.glob(D+'/n*_J*_i*.json'):
    d=json.load(open(f)); reps=list(d['reps'].values())
    data['%s_J%g'%(d['snr'],d['J'])].setdefault(d['inst'],{}).update({m:[r[m]['R'] for r in reps] for m in reps[0]})
for c,ins in sorted(data.items()):
    I=sorted(ins); ms=[m for m in ins[I[0]] if all(m in ins[i] for i in I)]
    am={m:np.mean([np.mean(ins[i][m]) for i in I]) for m in ms}
    print(c, 'arith', {m:round(v) for m,v in sorted(am.items(), key=lambda kv: kv[1])})
    for m in ('G2','G4','G16','SMC16k16'):
        l=np.log([np.mean(ins[i][m]) for i in I])-np.log([np.mean(ins[i]['PCFTP']) for i in I]); a,b,u=tint(l,0.95)
        print('   %s/PCFTP %.2f [%.2f, %.2f]'%(m,np.exp(a),np.exp(b),np.exp(u)))
    r=np.array([np.mean(ins[i]['G1'])/np.mean(ins[i]['PCFTP']) for i in I])
    print('   G1/PCFTP per-inst median %.2f q90 %.2f max %.2f frac>1.5 %.2f'%(np.median(r),np.quantile(r,.9),r.max(),(r>1.5).mean()))
    if 'MFG' in ms:
        z=np.mean([min(ins[i]['MFG']) == 0 for i in I]); print('   MFG zero-regret fraction', z, 'MFG max', max(max(ins[i]['MFG']) for i in I))
