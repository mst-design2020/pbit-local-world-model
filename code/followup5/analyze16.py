# Aggregate s16 results: episode -> problem (mean over repeats) -> map-clustered bootstrap (PLAN_S16 decision rules).
import json, glob, os, sys, collections, numpy as np
D = sys.argv[1]; B = 2000; rng = np.random.default_rng(0)
rows = []
for f in glob.glob(os.path.join(D, 'n*_r*', '*', '*.json')):
    e = json.load(open(f)); parts = f.split(os.sep); size = int(parts[-3].split('_')[0][1:]); room = int(parts[-3].split('_r')[1])
    kind = parts[-2]; q, rest = os.path.basename(f)[:-5].split('_rep'); rep, ag = rest.split('_', 1)
    rows.append(dict(size=size, room=room, kind=kind, q=int(q[1:]), rep=int(rep), ag=ag, lt=e['loss_true'], lp=e['loss_plan'],
                     ok=float(e['reached']), ticks=e['ticks'], dl=e['deadline_frac'], det=e['detect'], fa=e['flags_false'], miss=e['missed']))
# problem-level means
P = collections.defaultdict(list)
for r in rows: P[(r['size'], r['room'], r['kind'], r['q'], r['ag'])].append(r)
prob = {k: {m: float(np.mean([x[m] for x in v])) for m in ('lt', 'lp', 'ok', 'ticks', 'dl', 'miss')} | {'n': len(v)} for k, v in P.items()}
agents = sorted({k[4] for k in prob}); groups = sorted({(k[0], k[2]) for k in prob})
def boot(vals_by_room, stat):
    rooms = list(vals_by_room); out = []
    for _ in range(B):
        rs = rng.choice(rooms, len(rooms)); v = np.concatenate([rng.choice(vals_by_room[r], len(vals_by_room[r])) for r in rs]); out.append(stat(v))
    return np.percentile(out, [5, 95])
def paired(size, kind, a, b, m):
    """per-problem differences a - b for metric m, grouped by room, only problems where both exist"""
    d = collections.defaultdict(list)
    for (s, r, k, q, ag), v in prob.items():
        if s == size and k == kind and ag == a and (s, r, k, q, b) in prob: d[r].append(v[m] - prob[(s, r, k, q, b)][m])
    return {r: np.array(x) for r, x in d.items()}
out = ['# s16 集計（' + D + '）', '', f'エピソード {len(rows)}、問い×エージェント {len(prob)}', '']
for size, kind in groups:
    out += [f'## {size}×{size} {kind}', '', '| エージェント | 問い | ゴール率 | 手の損(本物) | 手の損(表) | 考えた量/エピソード | 締切率 | 見落とし |', '|---|---|---|---|---|---|---|---|']
    for ag in agents:
        v = [p for k, p in prob.items() if k[0] == size and k[2] == kind and k[4] == ag]
        if not v: continue
        out.append(f"| {ag} | {len(v)} | {np.mean([x['ok'] for x in v]):.2f} | {np.mean([x['lt'] for x in v]):.4f} | {np.mean([x['lp'] for x in v]):.4f} | {np.mean([x['ticks'] for x in v]):.0f} | {np.mean([x['dl'] for x in v]):.2f} | {np.mean([x['miss'] for x in v]):.2f} |")
    out.append('')
# Main 1: A on vs off, B,C,D matched
out += ['## 主1 続きから（A）オン対オフ、B・C・D をそろえて', '', '| 組 | 比べ | 考えた量の比 中央値 | 手の損の差 上限95% | ゴール率の差 下限95% | 満たす |', '|---|---|---|---|---|---|']
for size, kind in groups:
    if kind == 'none': continue
    for Dm in (2, 8, 32):
        for bc in ('B0C0', 'B0C1', 'B1C0', 'B1C1'):
            a1, a0 = f'net_A1{bc}_D{Dm}', f'net_A0{bc}_D{Dm}'
            ratio = collections.defaultdict(list)
            for (s, r, k, q, ag), v in prob.items():
                if s == size and k == kind and ag == a1 and (s, r, k, q, a0) in prob: ratio[r].append(v['ticks'] / max(prob[(s, r, k, q, a0)]['ticks'], 1))
            if not ratio: continue
            med = float(np.median(np.concatenate(list(ratio.values()))))
            dl = paired(size, kind, a1, a0, 'lt'); dg = paired(size, kind, a1, a0, 'ok')
            up = boot(dl, np.mean)[1]; lo = boot(dg, np.mean)[0]
            ok = med <= 0.5 and up <= 0.002 and lo > -0.05
            out.append(f'| {size} {kind} | {bc} D{Dm}n | {med:.2f} | {up:+.4f} | {lo*100:+.1f}pt | {"○" if ok else "×"} |')
out.append('')
# Main 3: per kind, best setting within tolerance and least compute
out += ['## 主3 コースごとの最良セッティング（手の損が最小から許容内のうち考えた量が最小）', '']
for size, kind in groups:
    if kind == 'none': continue
    nets = [ag for ag in agents if ag.startswith('net_')]
    lt = {ag: np.mean([v['lt'] for k, v in prob.items() if k[0] == size and k[2] == kind and k[4] == ag]) for ag in nets}
    tk = {ag: np.mean([v['ticks'] for k, v in prob.items() if k[0] == size and k[2] == kind and k[4] == ag]) for ag in nets}
    Lmin = min(lt.values()); tol = Lmin + max(0.1 * Lmin, 0.0005); cand = [ag for ag in nets if lt[ag] <= tol]
    best = min(cand, key=lambda a: tk[a]); out.append(f'- {size} {kind}: {best}（損 {lt[best]:.4f}、量 {tk[best]:.0f}、最小の損 {Lmin:.4f}、許容内 {len(cand)} 通り）')
out.append('')
# false alarms and detection
out += ['## 旗', '']
for size, kind in groups:
    rs = [r for r in rows if r['size'] == size and r['kind'] == kind]
    det = [r['det'] for r in rs if r['det'] is not None]
    out.append(f'- {size} {kind}: 誤報の旗 {sum(r["fa"] for r in rs)}、検知したエピソード {len(det)}/{len(rs)}、検知までの歩 中央値 {np.median(det) if det else "-"}')
print('\n'.join(out))
