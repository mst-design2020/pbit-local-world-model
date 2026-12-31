# 相談（12-31 深夜）：P2 か、それ以上に良い次の一手はあるか（案を出してほしい）

まず、添付の「ここまでのまとめ」（plans/phys/まとめ_物理の筋_1231.md、下に全文）を読んでください。

著者の言葉：「ここで一度まとめて、その後についてみんなで話したい。俺としては P2 に進みたいけど、P2 以上に改善できるものがあるかもしれない」

お願いしたいことは2つです。

A. 公開の点検：下の「ここまでのまとめ」を公開してよいか。英語の報告にも同じ内容の節（§7a、P5段0）を足しています。言い過ぎ、事実の誤り、足りない限界、AIっぽい言い回しがあれば挙げてください。判定を「このまま公開してよい／直してから／公開しない方がよい」のどれかで最初に書いてください。

B. 案出し：
1. P2（予想外さから設定を自分で合わせる、アルゴリズムとしての主張だけ、相手は Liakoni 2021 など）より有望な次の一手があれば、最大3つ挙げてください。それぞれ次の4つを書いてください。
   - 問い（1文）
   - なぜ P2 より良いか
   - 一番近い先行研究（識別子つき、確かでなければそう書く）
   - 最初の小さな確かめ（数日以内に計算できるもの）と、止める条件
2. 原点の問い「物理で動く部品なら、物が動く世界を少ない見本・時間・電力で覚えられるか」のうち、まだ試していない筋で、勝ち目が一番ありそうなのはどれですか。正直に言ってください。電力は今の設計では負けています。
3. P2 をやるとしたら、P2 自体をもっと良くする変え方はありますか。
4. 逆に「これはやめた方がいい」という筋があれば挙げてください。

決まり：ハードコードはしない（数値は根拠つきで JSON に書く）。計算の前に計画を見せる。言い過ぎない。
日本語で、全体で800字程度。

---
# 物理で動く p-bit の筋：ここまでのまとめ（12-30〜12-31）

## 出発点
問い：「物理をAIに教えるなら、そのチップも物理で動け」。物が動く世界を覚えて追いかけるとき、熱で揺れる素子（sMTJ の p-bit）を使えば、普通のチップより少ない見本・時間・電力で済むか。
進め方：地図 P1（揺れの速さと世界の速さの比）→ P2（速さ・温度・見る時間を予想外さで自分で合わせる）→ P3（地形を学ぶ、ΔE・ΔS）→ P4（熱と電力）。1実験1問い、止める条件に当たれば先へ進まない。

## 分かったこと
1. 追いかけの作り方（P1〜P1d、ソフトの計算）
   - 観測を傾きとして足すだけでは、予想の段がなく、事前の分布より悪い（P1 下見）。
   - チップを並べても、短い観測パルスでは偏る（P1b）。前の状態を覚えて直すと偏りは消えたが、読み出しが足りない（P1c）。
   - 覚えた状態から観測なしで自由に走る鎖（前向きサンプル）で数えれば、チップ64個×16本で正確なフィルタとの差が目標以内（0.095、地形の62%）。僅差の通過（P1d）。
2. 電力（P4a・H1・P4b・P5段0）
   - 32マスの世界では、物理の直しに急なパルスが要り、正確なフィルタの4.7万倍（P4a）。
   - 4×4 イジング場（少数の場所を雑音つきで観測）では、粒子フィルタ N=128 が合格し、安い近似は届かない（H1、事前登録 osf.io/87w5x）。
   - そこで「予想は sMTJ、重み付けと選び直しはデジタル」の組み合わせは、一番安いデジタルの粒子フィルタの22倍（P4b、事前登録 osf.io/3ymfd）。原因の約9割は、セルに電流を流し続けること。
   - 電圧で傾けて瞬間だけ読めば、確率で0か1を決める部分は、普通の乱数＋比較器より安くなりうる（P5段0、事前登録なしの見積もり）。8ビットの細かさ・素子の速さ 8 ns で約5倍（C-2C 型の DAC を相手にすると約2倍）。4ビットでは2倍弱で、65 ns では負け。素子が数十 ns 以下の速さで、駆動回路が小さいことが条件。
   - ただしその部分の割合は小さい。全部デジタルの更新と比べると、結合16で1.5%（95%点 5%）、256で0.09%。アナログのクロスバーと比べると、減らせる上限は 8 ns で、結合16のとき4ビットで25%・8ビットで67%、4096では0.3〜2%。結合が増えるほど割合は小さくなる。
   - 前提：傾けはクロスバーのアナログ出力で直接行う（DAC は要らない置き方）。傾けで必要な細かさと直線性が出ること、電流を電圧に変える回路などの周辺は、どちらの方式にも入れていない。

## 一文で
調べた世界と設計では、重みの計算まで含めた全体で電力の得は見つからなかった。得は確率のビットを作る部分に限られ、その部分は、全部デジタルと比べれば数%以下、アナログのクロスバーと比べても結合が増えるほど小さな割合だった。追いかけの作り方としては、前向きサンプルで読む形が、正確なフィルタに僅差で届いた。

## 限界
- 電力はすべて論文の数字による見積もりで、実物は測っていない。
- 世界は2種類（32マスの地形、4×4 イジング場）だけ。
- P1d の前向きサンプルは理想の抽出で、素子の誤差は入れていない。

## まだ開いている問い
- P2：予想外さから設定を自分で合わせられるか。電力とは別の、アルゴリズムの問い。近い先行研究に Liakoni ほか 2021（arXiv:1907.02936）がある。
- 時間：P4b では観測1回あたり、組み合わせ方式が約 6.6 µs、デジタル専用チップが約 82 ns の見積もり。
- 面積・値段、確率の細かさ。
- P3：動きながら地形を学ぶ。p-bit の学びには、12-07 の迷路で壁があった。
- 原点の問い「少ない見本で覚えられるか」は、電力とは別の問いで、まだ手つかず。

## 置き場
英語の報告 report/phys/report.md（H1・P4a・P4b・地図は main で公開済み、§7a 段0 は作業ブランチ）。各段の結果 plans/phys/RESULT_*.md、plans/phys/p5/、相談 plans/phys/p2/。


---
英語の報告 §7a（P5段0）全文：

## 7a. Follow-up: break-even of the probability-generating part (P5 stage 0, not registered)

After P4b we asked a narrower question: if the weighted sum is computed in the same analog crossbar, when is an sMTJ cheaper than a conventional random-number generator plus comparator for turning that sum into a random bit? The plan, ranges and code were frozen before the single run (commit ba51b83de; `plans/phys/p5/PLAN_P5_breakeven_v1.md`, `results/phys/p5s0_ranges.json`, `code/phys/p5_breakeven.py`). It is a closed-form estimate with literature numbers, not a preregistered experiment.

Per independent sample (interval 2τ, τ the mean dwell time without tilt; Daniels et al. 2020) we compared:

- H′, the P4b cell as frozen (bias current held for the whole interval);
- H″, an sMTJ tilted by a voltage-controlled mechanism (Jia et al. 2024 report about 40 nW) and read only at the sampling instant by a precharge sense amplifier (2–20 fJ per read; Vodenicarevic et al. 2018), plus a driver and a hold capacitor;
- C, a comparator against a k-bit random threshold from a capacitive DAC.

Medians over 10,000 draws:

| | Energy per sample |
|---|---|
| C, k = 4 / 8 | 25 fJ / 72 fJ (k = 8: 5–95% 32–203 fJ) |
| H′ at the P4b correlation times | 27 pJ |
| H″ at τ = 8 ns / 65 ns / 0.3 µs | 15 fJ / 28 fJ / 79 fJ |

- H′ is never cheaper than C at k = 4 or 8 for τ ≥ 8 ns.
- H″ is cheaper than C in most draws when τ is short: at k = 8 the median ratio crosses 1 near τ ≈ 250 ns (k = 4: ≈ 40 ns). At 65 ns, H″ loses at k = 4 (median ratio 1.13). The points at 8 ns and 65 ns combine the speed of one reported device (Hayakawa et al. 2021; the 130 ns sampling time of Iftakher et al. 2026) with the tilt power of another (Jia et al. 2024). They are not measurements of a single device, so the pre-set rule for continuing ("a reported device below the line") is not strictly met.
- Assumptions. H″ is tilted directly by the analog crossbar output, so it needs no DAC; C needs its DAC only to make the random threshold. If the weighted sum were digital, H″ would also need a DAC, but the comparison against the all-digital update is an upper bound, so that conclusion is unchanged. We assume the tilt can reach the needed resolution and linearity, and neither H″ nor C includes the transimpedance amplifier or other crossbar periphery.
- The result depends strongly on the assumed driver power and on the DAC type. With a C-2C DAC, C at k = 8 drops to about 33 fJ.
- **Upper bounds (no crossbar periphery).** In an all-digital update the random part (k = 8 plus one compare) is a median of 1.5% of the energy for 16 couplings (95th percentile 5%), 0.09% for 256 and 0.006% for 4096. Against C with a crossbar, the upper bound on the saving from H″ at 8 ns is 25%, 4% and 0.3% for 16, 256 and 4096 couplings at the primary k = 4 (67%, 24% and 2% at k = 8). The saving per sample does not depend on the number of couplings, so its share falls as the weighted sum grows.

In one sentence: using the free thermal fluctuation with a voltage tilt and an instantaneous read can make the probability-generating step cheaper than a random-number generator and comparator, if the device is fast (tens of nanoseconds or less) and the driver is small: about five times at k = 8 and 8 ns (about two times against a C-2C DAC), less than two times at k = 4, and a loss at k = 4 and 65 ns; but against an all-digital update that step is a few percent of the energy or less, and against an analog crossbar its share shrinks as networks become more densely connected. Results: `plans/phys/p5/RESULT_P5s0_1231.md`, `results/phys/p5s0_breakeven.json`. The plan and the results were reviewed by a separate Claude instance, ChatGPT, Gemini and Grok; their corrections changed wording only, not the computation.

