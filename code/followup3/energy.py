# 速さ・電力の見積もり（12-07）：本番で数えた手間 × 公開されている1回あたりの電力。測ったのではなく掛け算の見積もり。
# 定数（出典）：
#  普通の計算機で「確からしさ×値」を1項足す電力：3段で幅を持たせる
#    10 pJ（新しい半導体で表が手元の記憶に乗る、楽観）／100 pJ（中ほど）／1000 pJ（表を外の記憶から読む）
#    元：Horowitz ISSCC 2014（45nm：32bit掛け算3.7pJ・足し算0.9pJ、32bitを外の記憶から読む約640pJ）からの大まかな幅
#  p-bit 1回の更新：FPGA 0.05 nJ（測定、Nature Commun. 2025 / arXiv 2503.10302、隣は最大6）
#                    sMTJ 2e-5 nJ（同論文の見込み：100万個・1ns・20W、まだ作られていない）
#  引く1回（行き先を1つ選んで0/1を写す）を p-bit 1回の更新と同じとみなす（甘めの仮定：実際は数百通りから選ぶ仕組みが要る）
#  手を選ぶ所の読み（状態×手5×M=4）と、引くための表を作る手間（1回）は普通の計算機の電力で数える
import json, os, numpy as np
import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else 'main/result.json'
r = json.load(open(SRC))
E_dig = {'楽観10pJ': 10e-12, '中100pJ': 100e-12, '外記憶1nJ': 1e-9}
E_pb = {'FPGA(測定)0.05nJ': 0.05e-9, 'sMTJ(見込み)20fJ': 2e-14}
rows = []
for room, o in r['rooms'].items():
    NS = o['stats']['NS']; setup = o['setup_terms']; t = o['terms_per_q']
    for K in (128, 256):
        tot = t[f'pbit_sK{K}']; H = (tot - setup) / (NS * (K + 20))
        draws = H * NS * K; looks = H * NS * 20
        rows.append(dict(room=room, K=K, H=H, draws=draws, looks=looks, setup=setup, vi_keep=t['vi_keep'], vi_full=t['vi_full'],
                         succ=o['success'][f'pbit_sK{K}'], succ_vi=o['success']['vi_full']))
out = []
for d in rows:
    for kd, ed in E_dig.items():
        e_vi = d['vi_keep'] * ed
        e_dig_sample = (d['draws'] + d['looks'] + d['setup']) * ed       # 同じ引き方を普通の計算機で（Kearns 型）
        for kp, ep in E_pb.items():
            e_pb = d['draws'] * ep + (d['looks'] + d['setup']) * ed + d['draws'] / 32 * ed   # 写しの平均を数える足し算（32個まとめて1回）も入れる
            out.append(dict(room=d['room'], K=d['K'], digital=kd, pbit=kp, E_vi_keep_uJ=e_vi * 1e6, E_digital_sampling_uJ=e_dig_sample * 1e6,
                            E_pbit_uJ=e_pb * 1e6, ratio_pbit_vs_vikeep=e_pb / e_vi))
json.dump(dict(rows=rows, energy=out), open(os.path.join(os.path.dirname(SRC), 'energy.json'), 'w'), indent=1, ensure_ascii=False)
# まとめ：K=256（成功率が値反復に近い方）で、部屋1〜5の比の幅
for K in (128, 256):
    for kd in E_dig:
        for kp in E_pb:
            v = [x['ratio_pbit_vs_vikeep'] for x in out if x['K'] == K and x['digital'] == kd and x['pbit'] == kp]
            print(f'K={K} 普通={kd} p-bit={kp}: p-bitの電力／捨てる工夫の値反復 = {min(v):.3f}〜{max(v):.3f}')
# 速さ：1問の道探し。p-bitは歩ごとに全部の写しを一斉に更新（100万個機 1MHz＝1µs/回、arXiv 2606.25313）、手を選ぶ読みは普通の計算機。
for d in rows:
    if d['K'] == 256:
        print(f"部屋{d['room']}: 歩 H≈{d['H']:.0f}, p-bitの一斉更新の時間≈{d['H']:.0f} µs（1MHz）／{d['H']*1e-3:.2f} µs（1GHz見込み）, 同時に要るp-bit {d['draws']/d['H']/1e3:.0f}千個, 捨てる工夫の項 {d['vi_keep']/1e6:.1f}百万（毎秒10億項の計算機で {d['vi_keep']/1e9*1e3:.1f} ms）, 手を選ぶ読み {d['looks']/1e6:.2f}百万")
