"""s19 analysis: lines 1, 1b, 2 as fixed in plans/PLAN_S19_ja.md (map-level bootstrap, one-sided 95%)."""
import json, glob, os, sys, numpy as np
from collections import defaultdict
ROOT = sys.argv[1] if len(sys.argv) > 1 else '/tmp/s19main'
B = 2000; RNG = np.random.default_rng(19)
D = defaultdict(dict)   # (size, map, kind, q) -> agent -> episode
for f in glob.glob(f'{ROOT}/n*_r*/*/q*_*.json'):
    p = f.split('/'); size, r = p[-3][1:].split('_r'); kind = p[-2]; q, ag = p[-1][:-5].split('_', 1)
    D[(int(size), int(r), kind, int(q[1:]))][ag] = json.load(open(f))

def pairs(size, kind, a, b, key):
    """per map: lists of (a, b) values over problems where both ran and the change happened."""
    out = defaultdict(list)
    for (s, r, k, q), ags in D.items():
        if s != size or k != kind or a not in ags or b not in ags: continue
        ea, eb = ags[a], ags[b]
        if ea['loss_post'] is None or eb['loss_post'] is None: continue
        out[r].append((ea[key], eb[key]))
    return out

def boot(maps, stat):
    keys = sorted(maps); pt = stat([maps[k] for k in keys])
    bs = [stat([maps[keys[i]] for i in RNG.integers(0, len(keys), len(keys))]) for _ in range(B)]
    return pt, float(np.nanpercentile(bs, 95)), len(keys)

def mean_map_ratio(ms):   # mean over maps of (sum a / sum b)
    v = [sum(x for x, _ in m) / max(sum(y for _, y in m), 1e-300) for m in ms]; return float(np.mean(v))
def ratio_of_sums(ms):
    a = sum(x for m in ms for x, _ in m); b = sum(y for m in ms for _, y in m); return a / b if b > 0 else np.nan
def mean_diff(ms):        # mean over maps of mean(a - b)
    return float(np.mean([np.mean([x - y for x, y in m]) for m in ms]))

def compare(size, kind, a, b):
    u = pairs(size, kind, a, b, 'updates_post'); l = pairs(size, kind, a, b, 'loss_post')
    t = pairs(size, kind, a, b, 'ticks_post'); c = pairs(size, kind, a, b, 'sec')
    if not u: return None
    ur = boot(u, mean_map_ratio); lr = boot(l, ratio_of_sums); ld = boot(l, mean_diff)
    return dict(n_maps=ur[2], n_eps=sum(len(v) for v in u.values()), upd_ratio=ur[0], upd_ratio_hi=ur[1], upd_ratio_sums=ratio_of_sums(list(u.values())),
                loss_a=float(np.mean([x for m in l.values() for x, _ in m])), loss_b=float(np.mean([y for m in l.values() for _, y in m])),
                loss_ratio=lr[0], loss_ratio_hi=lr[1], loss_diff=ld[0], loss_diff_hi=ld[1],
                tick_ratio=ratio_of_sums(list(t.values())), sec_ratio=ratio_of_sums(list(c.values())))

def loss_ok(c): return c['loss_ratio_hi'] <= 1.25 or c['loss_diff_hi'] <= 0.0005
def fmt(c): return ('maps %d eps %d | upd %.3f (hi %.3f, sums %.3f) ticks %.3f cpu %.3f | loss %.2e vs %.2e ratio %.3f (hi %.3f) diff %.1e (hi %.1e)'
                    % (c['n_maps'], c['n_eps'], c['upd_ratio'], c['upd_ratio_hi'], c['upd_ratio_sums'], c['tick_ratio'], c['sec_ratio'], c['loss_a'], c['loss_b'],
                       c['loss_ratio'], c['loss_ratio_hi'], c['loss_diff'], c['loss_diff_hi']))
sizes = sorted({k[0] for k in D}); deltas = ['0.05', '0.025', '0.0125']
L = []; P = L.append
P('# s19 集計（自動生成 analyze19.py）\n'); P(f'エピソード数 {sum(len(v) for v in D.values())}, 問 {len(D)}\n')
P('## 線1（遮断：A1 対 S17）と線1b（A1 対 Um）')
ok1 = ok1b = True; full = True
for s in sizes:
    for dl in deltas:
        c = compare(s, 'block', f'A1_d{dl}', f'S17_d{dl}'); cb = compare(s, 'block', f'A1_d{dl}', f'Um_d{dl}')
        if c is None or cb is None: P(f'- {s} δ={dl}: データなし'); full = False; continue
        l1 = c['upd_ratio_hi'] < 0.9 and loss_ok(c); l1b = cb['loss_diff_hi'] <= 0.0005 and cb['loss_a'] <= cb['loss_b']
        ok1 &= l1; ok1b &= l1b
        P(f'- {s} δ={dl} 線1 {"○" if l1 else "×"}: {fmt(c)}'); P(f'  - 線1b {"○" if l1b else "×"} (A1 対 Um): {fmt(cb)}')
P(f'\n**線1 {"○" if ok1 and full else "×"}、線1b {"○" if ok1b and full else "×"}**（全条件で満たすとき○）\n')
P('## 線2（副コース、δ=2.5%：A1 対 S17、更新回数の点推定 ≤1 かつ損失の守り）')
ok2 = True
for kind in ['gust_detour', 'mild', 'none']:
    for s in sizes:
        c = compare(s, kind, 'A1_d0.025', 'S17_d0.025')
        if c is None: P(f'- {kind} {s}: データなし'); ok2 = False; continue
        l2 = c['upd_ratio_sums'] <= 1 and loss_ok(c); ok2 &= l2
        P(f'- {kind} {s} {"○" if l2 else "×"}: {fmt(c)}')
        cu = compare(s, kind, 'A1_d0.025', 'Um_d0.025')
        if cu: P(f'  - 参考 A1 対 Um: {fmt(cu)}')
P(f'\n**線2 {"○" if ok2 else "×"}**\n')
P('## 参考（判定なし、遮断 δ=2.5%）')
for s in sizes:
    for a in ['A1r_d0.025', 'A1o_d0.025', 'A2F_d0.025', 'Um_d0.025', 'PS_d0.025'] + [f'F_{m}n' for m in (1, 2, 4, 8)] + ['vi_model', 'vi_true']:
        c = compare(s, 'block', a, 'S17_d0.025')
        if c: P(f'- {s} {a} 対 S17: {fmt(c)}')
P('\n## 診断（遮断、平均）')
for s in sizes:
    for a in [f'{x}_d{dl}' for dl in deltas for x in ('S17', 'A1', 'Um')]:
        es = [v[a] for k, v in D.items() if k[0] == s and k[2] == 'block' and a in v and v[a]['loss_post'] is not None]
        if not es: continue
        g = lambda key: np.nanmean([np.nan if e.get(key) is None else e[key] for e in es])
        P(f'- {s} {a}: n {len(es)} 誤って落ち着いた割合 {g("false_settled"):.3f} 一致率 {g("agree"):.3f} モデル上リグレット {g("diag_err"):.2e} |m-V| {g("diag_dv"):.4f} 締め切り {g("deadline"):.2f} 変化状態の更新率 {g("rate_changed"):.3f} 他 {g("rate_other"):.3f} 下見 {g("warm_ticks"):.0f}')
print('\n'.join(L))
