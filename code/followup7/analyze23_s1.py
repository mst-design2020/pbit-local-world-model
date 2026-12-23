# s23 stage 1 (2026-12-24): calibration of the noise of the action-value difference, before and after E1/E2-b.
# usage: analyze23_s1.py DEV_ROOT REP_ROOT
import sys, os, json, glob, numpy as np
dev, rep = sys.argv[1], sys.argv[2]

def gam(n): return 1 - 1 / (2 * n)

def load(root):
    out = []
    for f in glob.glob(os.path.join(root, 'n*_r*', '*', 'q*_*.json')):
        if f.endswith('problems.json'): continue
        e = json.load(open(f)); p = f.split(os.sep); n = int(p[-3].split('_')[0][1:]); e['_n'] = n; e['_map'] = p[-3]; e['_kind'] = p[-2]
        b = os.path.basename(f)[:-5].split('_', 1)[1]; r = 0
        if '_r' in b and b.rsplit('_r', 1)[1].isdigit(): b, r = b.rsplit('_r', 1); r = int(r)
        e['_ag'] = b; e['_rep'] = r; e['_q'] = int(os.path.basename(f)[1]); out.append(e)
    return out

def zstats(z):
    z = np.array(z); return 'n %4d  mean %+.2f  sd %.2f  |z|>2 %.3f' % (len(z), z.mean(), z.std(), (np.abs(z) > 2).mean()) if len(z) else 'n 0'

E = load(dev)
print('== z at the stopping point, the pair the rule used: z = (exact model gap - network gap) / sigma ==')
for n in (16, 24):
    for kind in ('block', 'none'):
        for ag in ('ELed', 'ELedg', 'ELed2'):
            z = [(x['mgap'] - x['gp']) / x['sg'] for e in E if e['_n'] == n and e['_kind'] == kind and e['_ag'] == ag for x in e['seq'] if x.get('sg', 0) > 0]
            print(f'{n} {kind:5s} {ag:6s}', zstats(z))
print()
print('== fixed pair (best and second best of the exact model at the agent state), the same network values, both variance forms ==')
print('   network gap read with the discount gamma for every agent; sigma_sum = old form, sigma_diag = E2-b')
for n in (16, 24):
    g = gam(n)
    for kind in ('block', 'none'):
        for ag in ('ELed', 'ELedg', 'ELed2'):
            zs, zd = [], []
            for e in E:
                if e['_n'] != n or e['_kind'] != kind or e['_ag'] != ag: continue
                for x in e['seq']:
                    pr = x.get('pairs')
                    if not pr: continue
                    qm = np.array(x['qm']); o = np.argsort(-qm); a, b = int(o[0]), int(o[1])
                    Q2 = np.array(pr['Q2']) * (1.0 if ag != 'ELed' else g)
                    d = (qm[a] - qm[b]) - (Q2[a] - Q2[b]); ss = pr['sd_sum'][a][b]; sd = pr['sd_diag'][a][b]
                    if ss > 0: zs.append(d / ss)
                    if sd > 0: zd.append(d / sd)
            print(f'{n} {kind:5s} {ag:6s} sum ', zstats(zs)); print(f'{"":15s} diag', zstats(zd))
print()
print('== updates and loss after the change, relative to S17_d0.025 (pooled over maps, dev maps) ==')
for n in (16, 24):
    for kind in ('block', 'none'):
        base = {(e['_map'], e['_q'], e['_rep']): e for e in E if e['_n'] == n and e['_kind'] == kind and e['_ag'] == 'S17_d0.025'}
        for ag in ('ELed', 'ELedg', 'ELed2'):
            u = [0, 0]; l = [[], []]
            for e in E:
                if e['_n'] != n or e['_kind'] != kind or e['_ag'] != ag: continue
                k = (e['_map'], e['_q'], e['_rep']); b = base.get(k)
                if b is None or e['loss_post'] is None or b['loss_post'] is None: continue
                u[0] += e['updates_post']; u[1] += b['updates_post']; l[0].append(e['loss_post']); l[1].append(b['loss_post'])
            if u[1]: print(f'{n} {kind:5s} {ag:6s} updates x{u[0] / u[1]:.2f}  loss {np.mean(l[0]):.5f} vs S17 {np.mean(l[1]):.5f}  (n={len(l[0])})')
print()
print('== measured spread across independent sampling (same problem, same warm-up, different network seeds), step 0 ==')
R = load(rep)
for ag in ('ELed', 'ELed2'):
    rows = []
    for key in sorted({(e['_map'], e['_q']) for e in R if e['_ag'] == ag}):
        es = [e for e in R if e['_ag'] == ag and (e['_map'], e['_q']) == key and e['seq'] and e['seq'][0].get('pairs')]
        if len(es) < 4: continue
        x0 = [e['seq'][0] for e in es]; qm = np.array(x0[0]['qm']); o = np.argsort(-qm); a, b = int(o[0]), int(o[1])
        g = gam(es[0]['_n']); sc = g if ag == 'ELed' else 1.0
        gaps = np.array([(np.array(x['pairs']['Q2'][a]) - np.array(x['pairs']['Q2'][b])) * sc for x in x0])
        rows.append((key, len(es), gaps.std(ddof=1), np.mean([x['pairs']['sd_sum'][a][b] for x in x0]), np.mean([x['pairs']['sd_diag'][a][b] for x in x0])))
    for key, k, sm, ss, sd in rows:
        print(f'{ag:6s} {key[0]} q{key[1]} reps {k}: measured sd {sm:.2e}  predicted sum {ss:.2e} (x{ss / max(sm, 1e-30):.1f})  diag {sd:.2e} (x{sd / max(sm, 1e-30):.1f})')
