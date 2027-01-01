# ★段0 の集計（計画 v0.4 §2「崩れた」の定義・§3 通過の条件）。凍結してから1回だけ流す。
# 使い方：python3 analyze.py dev1|dev2|confirm [出力 json]
import sys, os, json, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..')
RANGES = json.load(open(os.path.join(ROOT, 'results', 'star', 's0_ranges.json')))
NBOOT = 2000; BS = np.random.default_rng(20270101)
PAIRS = [('L1', 'L0'), ('L1c', 'L1'), ('L1a', 'L1'), ('L2', 'L1a'), ('L3', 'L2_128'), ('L3samp', 'L3')]


def load(stage, kind):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, 'results', 'star', stage, kind, '*.json')))]


def metric01(r, world, samp=False):
    q = r['q_sampling' if samp else 'q']['fwd']['all']
    return q['top'] if world == 'det' else q['tv']


def ladder_table(runs):
    """(段, 世界) → {(マップ, シード): 値}"""
    T = {}
    for r in runs:
        T.setdefault((r['rung'], r['world']), {})[(r['seed'], r['train_seed'])] = metric01(r, r['world'])
        if r['rung'] == 'L3':
            T.setdefault(('L3samp', r['world']), {})[(r['seed'], r['train_seed'])] = metric01(r, r['world'], True)
        if r.get('first_maze_acc') is not None:
            T.setdefault((r['rung'], 'det_firstmaze'), {})[(r['seed'], r['train_seed'])] = r['first_maze_acc']
    return T


def map_boot(diff):
    """diff: {(マップ, シード): 差}。マップを単位に取り直し、マップの中はシードの平均"""
    maps = sorted({m for m, _ in diff}); per = np.array([np.mean([v for (m, _), v in diff.items() if m == mm]) for mm in maps])
    bs = [per[BS.integers(len(per), size=len(per))].mean() for _ in range(NBOOT)]
    return float(per.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(maps)


def broken01(T):
    out = []
    for world in ['det', 'slip']:
        for a, b in PAIRS:
            A, B = T.get((a, world), {}), T.get((b, world), {}); keys = sorted(set(A) & set(B))
            if not keys: continue
            # 「崩れ」の向き：det は正解率が下がる（b − a）、slip は全変動距離が上がる（a − b）
            d = {k: (B[k] - A[k]) if world == 'det' else (A[k] - B[k]) for k in keys}
            mean, lo, hi, nm = map_boot(d); thr = RANGES['broken_rule']['mean_paired_drop_points'] / 100 if world == 'det' else RANGES['broken_rule']['tv_increase']
            out.append(dict(world=world, pair=f'{a}-{b}', n=len(keys), maps=nm, drop_mean=mean, ci=[lo, hi], broken=bool(mean >= thr and lo > 0)))
    return out


def room_means(rows, key='tv'):
    """{(k, 部屋): 平均}"""
    d = {}
    for r in rows: d.setdefault((r['k'], r['room']), []).append(r[key])
    return {k: float(np.mean(v)) for k, v in d.items()}


def tama_table(runs):
    """形 → {(マップ, シード): {(k, 部屋): 平均}}。MLP は 1変数ずつ（tv_chain）と掛ける版（tv_product）"""
    T = {}
    for r in runs:
        key = (r['seed'], r['train_seed'])
        if r['form'] == 'MLP':
            T.setdefault('MLPchain', {})[key] = room_means(r['rows'], 'tv_chain'); T.setdefault('MLPproduct', {})[key] = room_means(r['rows'], 'tv_product')
        else:
            T.setdefault(r['form'], {})[key] = room_means(r['rows'])
    return T


def kmean(tab, k):
    return float(np.mean([v for (kk, _), v in tab.items() if kk == k]))


ELIGIBLE = ['B', 'Bp', 'C', 'C1', 'C4', 'D1', 'D2', 'D4']   # 形を選ぶ候補（A・A′ は比べるための全結合で、候補にしない：v0.4a）


def select_form(T):
    forms = [f for f in T if f in ELIGIBLE]
    score = {f: float(np.mean([(kmean(tab, 0) + kmean(tab, 1)) / 2 for tab in T[f].values()])) for f in forms}
    return min(score, key=score.get), score


def hier_boot(T, fa, fb, k, stat):
    """マップ→シード→部屋 の順に取り直す。stat(a, b) をそれぞれの平均から出す"""
    keys = sorted(set(T[fa]) & set(T[fb])); maps = sorted({m for m, _ in keys}); vals = []
    def est(sample):
        a = np.mean([T[fa][kk][(k, r)] for kk, r in sample]); b = np.mean([T[fb][kk][(k, r)] for kk, r in sample]); return a, b
    def draw(boot):
        samp = []
        ms = [maps[i] for i in BS.integers(len(maps), size=len(maps))] if boot else maps
        for m in ms:
            ss = [kk for kk in keys if kk[0] == m]; ss = [ss[i] for i in BS.integers(len(ss), size=len(ss))] if boot else ss
            for kk in ss:
                rooms = sorted(r for (kq, r) in T[fa][kk] if kq == k and (kq, r) in T[fb][kk])
                rr = [rooms[i] for i in BS.integers(len(rooms), size=len(rooms))] if boot else rooms
                samp += [(kk, r) for r in rr]
        return samp
    point = stat(*est(draw(False)), k); bs = []
    for _ in range(NBOOT): bs.append(stat(*est(draw(True)), k))
    return float(point), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def pass02(T, sel):
    out = {}
    for k in [0, 1]:
        keys = sorted(set(T['A']) & set(T[sel]) & set(T['MLPchain']))
        def frac(idx):
            a = np.mean([T['A'][kk][(k, r)] for kk, r in idx]); s = np.mean([T[sel][kk][(k, r)] for kk, r in idx])
            m = np.mean([T['MLPchain'][kk][(k, r)] for kk, r in idx])
            return (a - s) / (a - m) if a - m > 0 else -np.inf   # 分母が 0 以下なら埋めたことにしない（不通過）
        maps = sorted({m for m, _ in keys}); pts = []
        def draw(boot):
            samp = []; ms = [maps[i] for i in BS.integers(len(maps), size=len(maps))] if boot else maps
            for m in ms:
                ss = [kk for kk in keys if kk[0] == m]; ss = [ss[i] for i in BS.integers(len(ss), size=len(ss))] if boot else ss
                for kk in ss:
                    rooms = sorted(r for (kq, r) in T['A'][kk] if kq == k)
                    rr = [rooms[i] for i in BS.integers(len(rooms), size=len(rooms))] if boot else rooms
                    samp += [(kk, r) for r in rr]
            return samp
        p = frac(draw(False)); bs = [frac(draw(True)) for _ in range(NBOOT)]
        out[f'gap_fraction_k{k}'] = dict(point=float(p), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                         ok=bool(np.percentile(bs, 2.5) >= RANGES['pass_rule_stage0_2']['gap_fraction_ci_lower']))
    d = hier_boot(T, sel, 'MLPchain', 2, lambda a, b, k: a - b)
    m = RANGES['pass_rule_stage0_2']['noninferiority_clamp2_m']
    out['clamp2_minus_mlp'] = dict(point=d[0], ci=[d[1], d[2]], ok=bool(d[2] < m))
    out['pass'] = bool(sel in ELIGIBLE and out['gap_fraction_k0']['ok'] and out['gap_fraction_k1']['ok'] and out['clamp2_minus_mlp']['ok'])
    return out


def main(stage, outp):
    res = dict(stage=stage)
    lad = load(stage, 'ladder'); tam = load(stage, 'tama')
    if lad:
        T = ladder_table(lad)
        res['ladder_means'] = {f'{r}|{w}': float(np.mean(list(v.values()))) for (r, w), v in sorted(T.items())}
        if stage == 'dev1':
            res['hb_rule'] = {}
            for a, b in [('L1_512', 'L1_128'), ('L2_512', 'L2_128')]:
                A, B = T.get((a, 'det'), {}), T.get((b, 'det'), {}); ks = sorted(set(A) & set(B))
                res['hb_rule'][f'{a}-{b}'] = float(np.mean([A[k] - B[k] for k in ks])) if ks else None
            vals = [v for v in res['hb_rule'].values() if v is not None]
            res['hb_choice'] = 512 if vals and min(vals) >= RANGES['stage0_2']['H_b']['rule_points'] / 100 else 128
        if stage == 'confirm': res['broken'] = broken01(T)
    if tam:
        T2 = tama_table(tam)
        res['tama_means'] = {f: {str(k): float(np.mean([kmean(t, k) for t in tabs.values()])) for k in range(3)} for f, tabs in T2.items()}
        if stage == 'dev2':
            sel, score = select_form(T2); res['selected_form'] = sel; res['select_score'] = score
            json.dump(dict(selected_form=sel, score=score), open(os.path.join(ROOT, 'results', 'star', 'dev_selection.json'), 'w'), ensure_ascii=False, indent=1)
        if stage == 'confirm':
            dev = json.load(open(os.path.join(ROOT, 'results', 'star', 'dev_selection.json')))
            res['selected_form'] = dev['selected_form']; res['stage0_2'] = pass02(T2, dev['selected_form'])
    json.dump(res, open(outp, 'w'), ensure_ascii=False, indent=1); print(json.dumps(res, ensure_ascii=False, indent=1)[:4000])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'results', 'star', f'analysis_{sys.argv[1]}.json'))
