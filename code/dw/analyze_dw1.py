"""Summarise DW1 stage 1 (3x3). usage: python analyze_dw1.py INDIR OUT_PREFIX
Writes OUT_PREFIX.json (all means) and OUT_PREFIX.md (tables). Stage 1 is descriptive (plan v2)."""
import sys, os, json, glob, re
import numpy as np

ind, outp = sys.argv[1], sys.argv[2]
runs = []
for f in sorted(glob.glob(os.path.join(ind, '*.json'))):
    runs.append(json.load(open(f)))
conds = sorted({(r['J'], r['snr'], r['rho']) for r in runs})
keys = ['Rmean', 'R2', 'tv', 'tv2', 'me', 'mx', 'pc', 'tvpi', 'tvnu']


def boot_ci(d, B=10000, seed=0):
    d = np.asarray(d, float)
    if len(d) < 2:
        return [float('nan')] * 2
    rs = np.random.RandomState(seed)
    m = d[rs.randint(0, len(d), (B, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


summ = {}
for c in conds:
    rr = [r for r in runs if (r['J'], r['snr'], r['rho']) == c]
    ms = list(rr[0]['methods'].keys())
    S = {'n_inst': len(rr), 'nflip_mean': float(np.mean([r['nflip'] for r in rr])), 'm': {}}
    for m in ms:
        d = {}
        for k in keys:
            v = [r['methods'][m].get(k) for r in rr]
            v = [x for x in v if x is not None]
            d[k] = float(np.mean(v)) if v else None
        dl = [r['methods'][m]['delay']['mean'] for r in rr if r['methods'][m]['delay']['mean'] is not None]
        de = [r['methods'][m]['delay_ex']['mean'] for r in rr if r['methods'][m]['delay_ex']['mean'] is not None]
        d['delay'] = float(np.mean(dl)) if dl else None
        d['delay_ex'] = float(np.mean(de)) if de else None
        d['ops'] = float(np.mean([sum(r['methods'][m]['ops']) for r in rr]))
        d['acc'] = float(np.mean([r['methods'][m]['acc'] for r in rr])) if 'acc' in rr[0]['methods'][m] else None
        S['m'][m] = d
    # paired regret differences (per instance mean regret per day)
    def pdiff(a, b):
        x = [r['methods'][a]['Rmean'] - r['methods'][b]['Rmean'] for r in rr]
        return dict(mean=float(np.mean(x)), ci=boot_ci(x))
    S['diff'] = {'WG16-FF': pdiff('WG16', 'FF'), 'WG128-FF': pdiff('WG128', 'FF'),
                 'WG16-EX': pdiff('WG16', 'EX'), 'FF-EX': pdiff('FF', 'EX'),
                 'WG16-CG16': pdiff('WG16', 'CG16'), 'WG1-CG1': pdiff('WG1', 'CG1'),
                 'WG16-WGg16': pdiff('WG16', 'WGg16'), 'PFM256-EX': pdiff('PFM256', 'EX'),
                 'WG1-WG16': pdiff('WG1', 'WG16')}
    summ['%g_%s_%g' % c] = S
json.dump(summ, open(outp + '.json', 'w'), indent=1)

# ---------------- markdown tables
L = ['# DW1 段1 集計（3×3、記述）', '',
     '数字はインスタンス平均。tv＝その日の予測分布と、同じ観測履歴での厳密な予測分布の全変動距離（1000日平均）。'
     'Rmean＝1日あたりリグレット（神託の最短路との差）。差は対応あり、[ ]はインスタンスのブートストラップ95%区間。', '']
show_tv = ['FF', 'FFmf', 'WG1', 'WG16', 'WG128', 'WGg128', 'WGproj128', 'WGp128', 'CG1', 'CG16', 'PF256', 'PFM256']
show_R = ['EX', 'FF', 'WG1', 'WG16', 'WG128', 'WGg16', 'WGproj16', 'WGp16', 'CG1', 'CG16', 'PF256', 'PFM256']
for J in sorted({c[0] for c in conds}, reverse=True):
    for snr in ('mid', 'hi', 'lo'):
        cc = [c for c in conds if c[0] == J and c[1] == snr]
        if not cc:
            continue
        L.append('## J=%g, SNR=%s（インスタンス %d）' % (J, snr, summ['%g_%s_%g' % cc[0]]['n_inst']))
        L.append('')
        L.append('予測分布のずれ tv')
        L.append('| ρ | 反転/試行 | ' + ' | '.join(show_tv) + ' |')
        L.append('|' + '---|' * (len(show_tv) + 2))
        for c in cc:
            S = summ['%g_%s_%g' % c]
            L.append('| %g | %.0f | ' % (c[2], S['nflip_mean']) + ' | '.join('%.3f' % S['m'][m]['tv'] for m in show_tv) + ' |')
        L.append('')
        L.append('WG のずれの分解（π と厳密の差＝外場予測の誤差 / 鎖の分布と π の差＝有限スイープの誤差）')
        L.append('| ρ | WG π-EX | WG1 鎖-π | WG16 鎖-π | WGg π-EX | WGproj π-EX | 辺ペア共分散誤差 FF | WG128 |')
        L.append('|---|---|---|---|---|---|---|---|')
        for c in cc:
            S = summ['%g_%s_%g' % c]['m']
            L.append('| %g | %.3f | %.3f | %.4f | %.3f | %.3f | %.4f | %.4f |' % (
                c[2], S['WG128']['tvpi'], S['WG1']['tvnu'], S['WG16']['tvnu'], S['WGg128']['tvpi'],
                S['WGproj128']['tvpi'], S['FF']['pc'], S['WG128']['pc']))
        L.append('')
        L.append('1日あたりリグレット')
        L.append('| ρ | ' + ' | '.join(show_R) + ' |')
        L.append('|' + '---|' * (len(show_R) + 1))
        for c in cc:
            S = summ['%g_%s_%g' % c]['m']
            L.append('| %g | ' % c[2] + ' | '.join('%.4f' % S[m]['Rmean'] for m in show_R) + ' |')
        L.append('')
        L.append('対応ありの差（1日あたり）')
        L.append('| ρ | WG16−FF | WG16−EX | FF−EX | WG16−CG16 | WG1−WG16 | WG16−WGg16 |')
        L.append('|---|---|---|---|---|---|---|')
        for c in cc:
            D = summ['%g_%s_%g' % c]['diff']
            L.append('| %g | ' % c[2] + ' | '.join('%+.4f [%+.4f, %+.4f]' % (D[k]['mean'], *D[k]['ci'])
                                                  for k in ('WG16-FF', 'WG16-EX', 'FF-EX', 'WG16-CG16', 'WG1-WG16', 'WG16-WGg16')) + ' |')
        L.append('')
        L.append('変化に気づく遅れ（日、平均。カッコは同じ履歴での厳密）')
        L.append('| ρ | EX | FF | WG16 | WGg16 | CG16 | PFM256 |')
        L.append('|---|---|---|---|---|---|---|')
        for c in cc:
            S = summ['%g_%s_%g' % c]['m']
            def dd(m):
                return '-' if S[m]['delay'] is None else '%.1f (%.1f)' % (S[m]['delay'], S[m]['delay_ex'])
            L.append('| %g | ' % c[2] + ' | '.join(dd(m) for m in ('EX', 'FF', 'WG16', 'WGg16', 'CG16', 'PFM256')) + ' |')
        L.append('')
open(outp + '.md', 'w').write('\n'.join(L))
print('\n'.join(L[:60]))
