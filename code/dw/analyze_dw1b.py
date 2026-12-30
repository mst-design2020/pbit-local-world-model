"""Summarise DW1 stage 1B. usage: python analyze_dw1b.py INDIR OUT_PREFIX  (writes .json and .md)"""
import sys, os, json, glob
import numpy as np

ind, outp = sys.argv[1], sys.argv[2]
runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ind, '*.json')))]
BANDS = {'slow (rho<=0.01)': lambda r: 0 < r <= 0.01, 'mid (rho=0.03)': lambda r: r == 0.03,
         'fast (rho>=0.1)': lambda r: r >= 0.1, 'all rho>0': lambda r: r > 0}
res = {'n_runs': len(runs)}
L = ['# DW1 段1B 集計（3×3）', '', '単位数 %d。J>0 の条件だけを平均（J=0 は点検用）。' % len(runs), '']

# ---------- P0
def mx(sel, m, key='tvpi_max'):
    v = [r['methods'][m][key] for r in runs if sel(r) and m in r['methods']]
    return max(v) if v else None
p0 = {m: mx(lambda r: r['rho'] == 0, m) for m in ('WGproj16', 'WGprojEX16', 'WGsa16', 'WGsa1', 'R:WGsa16', 'R:WGproj16', 'R:WGprojEX16', 'WG16')}
p0j = {m: mx(lambda r: r['J'] == 0, m) for m in ('WGsa16', 'WGsa1', 'R:WGsa16', 'WG16', 'WGproj16')}
p0_ok = all(v is not None and v < 1e-4 for k, v in p0.items() if k != 'WG16') and all(
    p0j[m] is not None and p0j[m] < 1e-6 for m in ('WGsa16', 'WGsa1', 'R:WGsa16'))
res['P0'] = dict(rho0_max_tvpi=p0, J0_max_tvpi=p0j, pass_=p0_ok)
L += ['## P0（点検）', '', 'ρ=0 での π と厳密の全変動距離の最大: ' + ', '.join('%s %s' % (k_, 'n/a' if v_ is None else '%.2g' % v_) for k_, v_ in p0.items()),
      '', 'J=0: ' + ', '.join('%s %s' % (k_, 'n/a' if v_ is None else '%.2g' % v_) for k_, v_ in p0j.items()), '', '判定: ' + ('○' if p0_ok else '×'), '']

# ---------- replay (common observations)
RP = ['R:FF', 'R:FFmf', 'R:WG1', 'R:WG16', 'R:WGsa1', 'R:WGsa16', 'R:WGproj16', 'R:WGprojEX16', 'R:CG1']
def band_mean(m, key, bsel, extra=lambda r: True):
    v = [r['methods'][m][key] for r in runs if r['J'] > 0 and bsel(r['rho']) and extra(r)]
    return float(np.mean(v)) if v else float('nan')
res['replay'] = {}
L += ['## 同じ観測の再生実験（分布のずれ）', '']
for key, lab in (('tv', '全変動距離'), ('me', '辺ごとの周辺誤差'), ('pc', '辺ペア共分散の誤差')):
    L += ['### ' + lab, '', '| 帯 | ' + ' | '.join(m[2:] for m in RP) + ' |', '|' + '---|' * (len(RP) + 1)]
    for b, bs in BANDS.items():
        row = [band_mean(m, key, bs) for m in RP]
        res['replay'].setdefault(key, {})[b] = dict(zip(RP, row))
        L.append('| %s | ' % b + ' | '.join('%.3f' % v for v in row) + ' |')
    L.append('')
tvs, tvw = res['replay']['tv']['all rho>0']['R:WGsa16'], res['replay']['tv']['all rho>0']['R:WG16']
tvs1, tvw1 = res['replay']['tv']['all rho>0']['R:WGsa1'], res['replay']['tv']['all rho>0']['R:WG1']
p1 = tvs <= tvw - 0.02
res['P1'] = dict(WGsa16=tvs, WG16=tvw, primary='WGsa' if p1 else 'WG16',
                 WGsa1=tvs1, WG1=tvw1, secondary='WGsa1' if tvs1 <= tvw1 - 0.02 else 'WG1')
L += ['## P1（段2の主の形）', '', 'TV: WGsa16 %.3f, WG16 %.3f → 主 = %s。副: WGsa1 %.3f, WG1 %.3f → %s' % (
    tvs, tvw, res['P1']['primary'], tvs1, tvw1, res['P1']['secondary']), '']

# ---------- closed loop
CL = ['EX', 'EXg', 'FF', 'FFg', 'FFmf', 'FFmfg', 'WG1', 'WG16', 'WG16g', 'WGind16', 'WGsa1', 'WGsa16',
      'WGproj16', 'WGprojEX16', 'CG1', 'CG16', 'PF256', 'PF1024', 'PFM256']


def ratio_ci(m, ref, key, bsel, B=10000):
    """log ratio of per-run means; average over the band's conditions within each instance
    (repeats and conditions pooled), bootstrap over instances."""
    by = {}
    for r in runs:
        if r['J'] > 0 and bsel(r['rho']):
            a, b = r['methods'][m][key], r['methods'][ref][key]
            if a > 0 and b > 0:
                by.setdefault(r['inst'], []).append(np.log(a / b))
    vals = np.array([np.mean(v) for v in by.values()])
    if len(vals) < 2:
        return [float('nan')] * 3
    rs = np.random.RandomState(0)
    bm = vals[rs.randint(0, len(vals), (B, len(vals)))].mean(1)
    return [float(np.exp(vals.mean())), float(np.exp(np.percentile(bm, 2.5))), float(np.exp(np.percentile(bm, 97.5)))]


res['closed'] = {}
for key, lab in (('Rmean', '実現リグレット'), ('xreg', '決定の指標（厳密な予測での期待の差）')):
    for ref in ('FF', 'FFmf'):
        L += ['## 閉ループ: %s、%s に対する比（インスタンスでブートストラップ95%%）' % (lab, ref), '',
              '| 手法 | ' + ' | '.join(BANDS) + ' |', '|' + '---|' * (len(BANDS) + 1)]
        for m in CL:
            row = [ratio_ci(m, ref, key, bs) for bs in BANDS.values()]
            res['closed'].setdefault(key, {}).setdefault(ref, {})[m] = dict(zip(BANDS, row))
            L.append('| %s | ' % m + ' | '.join('%.3f [%.3f, %.3f]' % tuple(x) for x in row) + ' |')
        L.append('')
L += ['## 閉ループ: 平均（J>0、ρ>0）', '', '| 手法 | Rmean | xreg | tv | 周辺誤差 | Brier | 経路を変えた日 | 同じ状態を引いた割合 | 遅れ |',
      '|---|---|---|---|---|---|---|---|---|']
for m in CL:
    def bm(k):
        return band_mean(m, k, BANDS['all rho>0'])
    dl = [r['methods'][m]['delay']['mean'] for r in runs if r['J'] > 0 and r['rho'] > 0 and r['methods'][m]['delay']['mean'] is not None]
    L.append('| %s | %.4f | %.4f | %.3f | %.3f | %.4f | %.2f | %.3f | %.1f |' % (
        m, bm('Rmean'), bm('xreg'), bm('tv'), bm('me'), bm('brier'), bm('switch'), bm('same_x'), np.mean(dl)))
L.append('')
L += ['## 粒子フィルタの健全性（J>0、ρ別）', '', '| ρ | PF256 ESS | PF256 異なる粒子 | PF1024 ESS | PF1024 異なる | PFM256 ESS | PFM256 異なる | PFM 受理率 |', '|---|---|---|---|---|---|---|---|']
for rho in sorted({r['rho'] for r in runs}):
    sel = lambda r: r['J'] > 0 and r['rho'] == rho
    f = lambda m, k: np.mean([r['methods'][m][k] for r in runs if sel(r)])
    L.append('| %g | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |' % (rho, f('PF256', 'ess'), f('PF256', 'uniq'), f('PF1024', 'ess'),
             f('PF1024', 'uniq'), f('PFM256', 'ess'), f('PFM256', 'uniq'), f('PFM256', 'acc')))
L.append('')
json.dump(res, open(outp + '.json', 'w'), indent=1)
open(outp + '.md', 'w').write('\n'.join(L))
print('\n'.join(L))
