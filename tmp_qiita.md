混雑が互いに相関している道路で、毎日1本の経路を選び、通った区間の所要時間だけが分かる、という問題を考えます。混雑を二値の変数で表し、事前分布をイジングモデルにすると、観測のあとの事後分布もイジングモデルのままです。そこで、事後分布からのサンプルに基づいて経路を選ぶ「トンプソンサンプリング」（Russo ほか 2018）を考えます。この記事では、熱浴法のギブスサンプリングを、前日の状態から有限回だけ続ける近似的な実装を示します（外部ライブラリは NumPy だけ、約90行）。後半で、同じ問題をもっと大きく比べた実験の結果を短くまとめます。

## 問題の形

- n×n の格子の各辺 $e$ を道路の区間とし、混雑 $x_e \in \{0,1\}$ を持たせます。出発地は左上、目的地は右下です。
- 事前分布は、辺どうしが頂点を共有すればつながる「線グラフ」の上の強磁性イジングモデルです。

$$
p(x) \propto \exp\Big(\sum_e h\,x_e + J \sum_{(e,f)} x_e x_f\Big)
$$

（$\sum_{(e,f)}$ は隣接する辺の組を1回ずつ数えます。）

- 観測：通った辺だけ $y_e = t^0_e(1 + a\,x_e) + \varepsilon,\ \varepsilon \sim N(0, \sigma^2)$。
- $x_e=1$ のときと $x_e=0$ のときの対数尤度の差を、その辺の外場 $H_e$（初期値は $h$）に足すだけで事後分布になります。

$$
H_e \leftarrow H_e + \frac{(y_e - t^0_e)^2 - (y_e - t^0_e(1+a))^2}{2\sigma^2}
$$

## 実装の要点

- **熱浴法のギブス更新**：変数 $e$ を、確率 $\sigma(H_e + J\sum_{f \sim e} x_f)$ で1にします（$\sigma$ はシグモイド関数）。
- **彩色ギブスサンプリング（chromatic Gibbs sampling）**：線グラフを貪欲法で彩色すると、同じ色の変数は互いに隣接しないので、まとめて更新できます（Gonzalez ほか 2011）。1スイープは「全部の色を1回ずつ」です。
- **ウォームスタート**：毎日、前日の状態から k スイープだけ回して、その状態をその日のサンプルとして使います。世界が変わらない設定なので、前日の事後分布と今日の事後分布は近く、少ないスイープで済むことを期待しています。ただし k スイープでは連鎖が十分に混ざらないので、これは事後分布からの近似的なサンプルで、日ごとのサンプルは互いに相関します（結合が強いと、混ざるのに数百スイープ以上かかることがあります）。また、観測で事後分布が大きく変わったときは、前日の状態から始めるのが有利とは限りません。

```python
import numpy as np
import heapq

def grid_edges(n):
    """n×n 格子の辺（頂点の組）の一覧"""
    E = []
    for i in range(n):
        for j in range(n):
            v = i * n + j
            if j + 1 < n: E.append((v, v + 1))
            if i + 1 < n: E.append((v, v + n))
    return E

def line_graph(E):
    """辺どうしが頂点を共有すれば隣接（線グラフ）"""
    by_v = {}
    for k, (a, b) in enumerate(E):
        by_v.setdefault(a, []).append(k); by_v.setdefault(b, []).append(k)
    nb = [set() for _ in E]
    for ks in by_v.values():
        for k in ks:
            nb[k].update(x for x in ks if x != k)
    return [sorted(s) for s in nb]

def greedy_coloring(nb):
    """同じ色の変数は互いに隣接しないので、同時に更新できる"""
    color = -np.ones(len(nb), int)
    for k in range(len(nb)):
        used = {color[m] for m in nb[k]}
        c = 0
        while c in used: c += 1
        color[k] = c
    return [np.flatnonzero(color == c) for c in range(color.max() + 1)]

def gibbs_sweeps(x, H, J, nb, classes, k, rng):
    """{0,1} イジング p(x) ∝ exp(Σ H_e x_e + J Σ x_e x_f) の熱浴法ギブス。k スイープ"""
    for _ in range(k):
        for cls in classes:
            field = H[cls] + J * np.array([x[nb[e]].sum() for e in cls])
            p = 1.0 / (1.0 + np.exp(-np.clip(field, -50, 50)))   # exp のオーバーフローを避ける
            x[cls] = (rng.random(len(cls)) < p).astype(np.int8)
    return x

def shortest_path(n, E, w):
    """左上から右下までのダイクストラ。通った辺の番号を返す"""
    adj = {}
    for k, (a, b) in enumerate(E):
        adj.setdefault(a, []).append((b, k)); adj.setdefault(b, []).append((a, k))
    s, g = 0, n * n - 1
    dist, prev, pq = {s: 0.0}, {}, [(0.0, s)]
    while pq:
        d, v = heapq.heappop(pq)
        if v == g: break
        if d > dist[v]: continue
        for u, k in adj[v]:
            nd = d + w[k]
            if nd < dist.get(u, np.inf):
                dist[u], prev[u] = nd, (v, k); heapq.heappush(pq, (nd, u))
    path, v = [], g
    while v != s:
        v, k = prev[v]; path.append(k)
    return path

def run(n=8, J=1.0, h=-2.0, a=0.5, sigma=1.0, T=300, k=16, seed=0):
    rng = np.random.default_rng(seed)
    E = grid_edges(n); nb = line_graph(E); classes = greedy_coloring(nb)
    m = len(E)
    # 真の混雑：事前分布からの近似サンプル（500スイープのギブス連鎖）
    x_true = gibbs_sweeps(np.zeros(m, np.int8), np.full(m, h), J, nb, classes, 500, rng)
    t0 = rng.uniform(1, 2, m)
    true_time = t0 * (1 + a * x_true)
    best = true_time[shortest_path(n, E, true_time)].sum()
    H = np.full(m, h)            # 事後分布の外場（観測で足されていく）
    x = np.zeros(m, np.int8)     # 前日の状態から続ける（ウォームスタート）
    regret = 0.0
    for t in range(T):
        x = gibbs_sweeps(x, H, J, nb, classes, k, rng)   # 事後分布から1つ引く
        path = shortest_path(n, E, t0 * (1 + a * x))     # その世界で最短の経路
        regret += true_time[path].sum() - best
        y = true_time[path] + rng.normal(0, sigma, len(path))
        # 観測 y ~ N(t0(1+a x), σ²) の対数尤度比を、通った辺の外場に足す
        H[path] += ((y - t0[path]) ** 2 - (y - t0[path] * (1 + a)) ** 2) / (2 * sigma ** 2)
    return regret

if __name__ == "__main__":
    for k in (1, 4, 16):
        r = [run(k=k, seed=s) for s in range(5)]
        print(f"k={k:2d}  平均リグレット {np.mean(r):7.1f}")
```

手元（CPU 1コア）で約14秒でした。出力の一例です。

```
k= 1  平均リグレット   128.9
k= 4  平均リグレット   106.6
k=16  平均リグレット   100.3
```

これは8×8・300日・乱数シード5つだけの例で、スイープ数による違いを示すためのものです。この数字から手法の優劣は言えません。また、この例では外場 $h$ を較正せずに置き、真の混雑も事前分布からの近似サンプル（500スイープのギブス連鎖）です。

## 大きく比べた実験の結果（まとめ）

同じ形の問題（16×16 までの格子、300〜1000日、インスタンス数十〜96個）で、サンプラーを比べた実験をしました。演算（積和・乱数・比較・exp/log・メモリの読み書き）を数えて、同じ演算数で比べています。演算数は実装によらない会計上の代理量で、実行時間やエネルギーを測ったものではありません。

- 相関をモデルに入れると、16×16・結合が強い条件で、独立モデル（較正した階層型の独立モデルを含む）の0.45〜0.70倍のリグレットでした。ただし事前に決めた判定基準を満たしたのは4条件中2つでした。
- 単調 coupling from the past（Propp & Wilson 1996）による厳密サンプリングは、同じ演算数のもとでは、安い近似（少ない粒子の SMC、平均場近似など）よりリグレットが小さくなりませんでした（探索的な比較）。事後分布の正確さと決定の良さは別のもの、という関連する指摘（Phan ほか 2019）とも整合的です。
- 1日16スイープのウォームスタートのギブス連鎖は、16×16・J = 1.2 の条件で、演算数が同じかそれ以下の手法から選んだ比較相手（4スイープの Swendsen–Wang）より良く、新しいインスタンスでの事前に決めた確認的検定も通りました（この1条件だけです）。
- 1日1スイープでは足りませんでした（判定基準を満たさず）。

すべて CPU 上のシミュレーションで、p-bit などのハードウェアは使っていません。

詳しい記事、技術報告、コード：
- Zenn：https://zenn.dev/mst_design2020/articles/554a26a9959920
- 技術報告（英語、PDF）：https://github.com/mst-design2020/pbit-local-world-model/blob/main/report/ts/report.pdf
- GitHub：https://github.com/mst-design2020/pbit-local-world-model

## 参考文献

- Russo, D. et al. (2018). A tutorial on Thompson sampling. *Foundations and Trends in Machine Learning* 11(1).
- Propp, J. G., & Wilson, D. B. (1996). Exact sampling with coupled Markov chains and applications to statistical mechanics. *Random Structures & Algorithms* 9(1–2).
- Swendsen, R. H., & Wang, J.-S. (1987). Nonuniversal critical dynamics in Monte Carlo simulations. *Physical Review Letters* 58.
- Gonzalez, J., Low, Y., Gretton, A., & Guestrin, C. (2011). Parallel Gibbs sampling: From colored fields to thin junction trees. *AISTATS*.
- Phan, M., Abbasi-Yadkori, Y., & Domke, J. (2019). Thompson sampling and approximate inference. *NeurIPS*.
