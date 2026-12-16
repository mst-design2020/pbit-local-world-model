# s18 analysis (written before the main results were read, 12-17 morning). Judgement lines of PLAN_S18 v2 section 8.
# Ratios are ratios of means over problems (loss after the change, true world); confidence by a bootstrap over maps
# (maps resampled with replacement, all problems of a map kept together), paired (same problems for both methods).
# Readings fixed here where the plan was not explicit:
#   line 1 uses the courses where knowing the change pays (gust_detour, block); line 2 uses mild and none.
#   "upper side of the 95% bootstrap below 1" (line 1) = the 95th percentile of the ratio / 0.9 is below 1, i.e. the
#   one-sided p-value p = P_boot(ratio >= 0.9) is <= alpha. A method passes line 1 if, in both sizes, at least 2 of the
#   3 budgets pass. P2 and P3 are adjusted together by Holm (alpha 0.05): the p-value of a method is the largest, over the
#   two sizes, of its second-smallest p over the budgets.
#   line 3 passes if, for every size and budget, the 95th percentile of loss(P2)/loss(PS) is <= 1.25.
import sys, os, json, glob, collections, numpy as np

def load(root):
    D = collections.defaultdict(dict)   # (size, map, kind, q) -> agent -> episode
    for f in glob.glob(os.path.join(root, 'n*_r*', '*', 'q*_*.json')):
        parts = f.split(os.sep); nr = parts[-3]; kind = parts[-2]; base = parts[-1][:-5]
        q, ag = base.split('_', 1); size = int(nr[1:].split('_')[0]); m = int(nr.split('_r')[1])
        D[(size, m, kind, int(q[1:]))][ag] = json.load(open(f))
    return D

def ratio_boot(D, size, kinds, a, b, nb=4000, seed=0):
    keys = [k for k in D if k[0] == size and k[2] in kinds and a in D[k] and b in D[k]
            and D[k][a]['loss_post'] is not None and D[k][b]['loss_post'] is not None]
    if not keys: return None
    maps = sorted(set(k[1] for k in keys)); byk = {m: [k for k in keys if k[1] == m] for m in maps}
    A = {m: np.array([D[k][a]['loss_post'] for k in byk[m]]) for m in maps}; B = {m: np.array([D[k][b]['loss_post'] for k in byk[m]]) for m in maps}
    sa = sum(A[m].sum() for m in maps); sb = sum(B[m].sum() for m in maps)
    rng = np.random.default_rng(seed); rs = []
    for _ in range(nb):
        pick = rng.choice(maps, len(maps)); x = sum(A[m].sum() for m in pick); y = sum(B[m].sum() for m in pick)
        rs.append(x / y if y > 0 else np.inf)
    rs = np.array(rs)
    return dict(ratio=sa / sb if sb > 0 else np.inf, lo=float(np.percentile(rs, 5)), hi=float(np.percentile(rs, 95)), n=len(keys),
                maps=len(maps), mean_a=sa / len(keys), mean_b=sb / len(keys), diff=(sa - sb) / len(keys), boot=rs)

def main(root, out):
    D = load(root); sizes = sorted(set(k[0] for k in D)); budgets = ['0.125', '0.25', '0.5']; L = []
    def p(*x): L.append(' '.join(str(y) for y in x))
    GAIN = ['gust_detour', 'block']; CALM = ['mild', 'none']
    p('# s18 結果（自動集計 analyze18.py）', root); p('')
    # table of mean losses
    for size in sizes:
        p(f'## {size}x{size}'); ks = [k for k in D if k[0] == size]
        p('問題数', len(ks), ' マップ数', len(set(k[1] for k in ks)))
        ags = sorted(set(a for k in ks for a in D[k]))
        for kind in ['gust_detour', 'block', 'mild', 'none']:
            row = []
            for ag in ags:
                v = [D[k][ag]['loss_post'] for k in ks if k[2] == kind and ag in D[k] and D[k][ag]['loss_post'] is not None]
                if v: row.append(f'{ag}={np.mean(v):.5f}')
            p(f'- {kind}: ' + ', '.join(row))
        p('')
    # line 1 and Holm
    res = {}
    for meth in ('cocc', 'rocc', 'c', 'crocc'):
        for size in sizes:
            for B in budgets:
                r = ratio_boot(D, size, GAIN, f'{meth}_B{B}_f', f'U_B{B}')
                if r: r['p'] = float((r['boot'] >= 0.9).mean()); res[(meth, size, B)] = r
    p('## 線1（回り道・遮断のコース、損の比 方法/U、比<0.9 の片側 p）')
    for (meth, size, B), r in sorted(res.items()):
        p(f'- {meth} n{size} B{B}: 比 {r["ratio"]:.3f} [90%: {r["lo"]:.3f}, {r["hi"]:.3f}] p={r["p"]:.3f} 問題{r["n"]} マップ{r["maps"]}')
    def hyp_p(meth):
        ps = []
        for size in sizes:
            v = sorted(res[(meth, size, B)]['p'] for B in budgets if (meth, size, B) in res)
            if len(v) < 2: return None
            ps.append(v[1])
        return max(ps) if ps else None
    hp = {m: hyp_p(m) for m in ('cocc', 'rocc')}
    p('仮説の p（2つの大きさのうち大きい方の、予算で2番目に小さい p）:', hp)
    order = sorted([m for m in hp if hp[m] is not None], key=lambda m: hp[m]); alive = True
    for i, m in enumerate(order):
        thr = 0.05 / (len(order) - i); ok = alive and hp[m] <= thr; alive = ok
        p(f'- Holm: {m} p={hp[m]:.3f} 線 {thr:.3f} → {"○" if ok else "×"}  (cocc=P2 主仮説, rocc=P3 副仮説)')
    p('')
    p('## 線2（最適行動が変わらない変化・変化なし、P2/U が 1.1 以下 または 差 ≤ 0.0005）')
    for size in sizes:
        for B in budgets:
            for kind in CALM:
                r = ratio_boot(D, size, [kind], f'cocc_B{B}_f', f'U_B{B}')
                if r: p(f'- n{size} B{B} {kind}: 比 {r["ratio"]:.3f} 差 {r["diff"]:.6f} → {"○" if (r["ratio"] <= 1.1 or abs(r["diff"]) <= 0.0005) else "×"}')
    p('')
    p('## 線3（P2/PS、95% 上側 ≤ 1.25 が全部の大きさと予算で）')
    allok = True
    for size in sizes:
        for B in budgets:
            r = ratio_boot(D, size, GAIN + CALM, f'cocc_B{B}_f', f'PS_B{B}')
            if r:
                ok = r['hi'] <= 1.25; allok &= ok
                p(f'- n{size} B{B}: 比 {r["ratio"]:.3f} [90%: {r["lo"]:.3f}, {r["hi"]:.3f}] → {"○" if ok else "×"}')
    p('線3:', '○' if allok else '×')
    p('')
    p('## 参考：P3/P2（回り道・遮断）と、変化した状態の更新率')
    for size in sizes:
        for B in budgets:
            r = ratio_boot(D, size, GAIN, f'rocc_B{B}_f', f'cocc_B{B}_f')
            if r: p(f'- n{size} B{B}: P3/P2 {r["ratio"]:.3f} [90%: {r["lo"]:.3f}, {r["hi"]:.3f}]')
            for ag in (f'U_B{B}', f'cocc_B{B}_f', f'rocc_B{B}_f'):
                rc = [D[k][ag]['rate_changed'] for k in D if k[0] == size and ag in D[k] and D[k][ag].get('rate_changed') is not None]
                ro = [D[k][ag]['rate_other'] for k in D if k[0] == size and ag in D[k] and D[k][ag].get('rate_other') is not None]
                if rc: p(f'  - {ag}: 変化した状態の更新率 {np.mean(rc):.3f}、それ以外 {np.mean(ro):.3f}')
    p('')
    p('## 計算量の確かめ（状態の更新回数 / (ティック×非ゴール状態数) の平均、PS はバックアップ回数）')
    for size in sizes:
        for B in budgets:
            for ag in (f'U_B{B}', f'cocc_B{B}_f', f'rocc_B{B}_f', f'PS_B{B}'):
                v = [(D[k][ag]['updates'], D[k][ag]['backups'], D[k][ag]['ticks'], D[k][ag]['steps']) for k in D if k[0] == size and ag in D[k]]
                if v: a = np.array(v, float); p(f'- n{size} {ag}: 更新 {a[:,0].mean():.0f}, バックアップ {a[:,1].mean():.0f}, ステップ {a[:,3].mean():.1f}')
    open(out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
