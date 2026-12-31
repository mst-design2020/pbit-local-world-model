# P4b review log

## v1 (1f72acecf)
Separate Claude: revise first, 13 changes: (1) mapping holds only for a latched, Poisson-clocked heat-bath cell;
(2) add digital ASIC p-bit / PF per attempt to the eligible set; (3) minimum digital precision, RNG per bit, Poisson
draw; (4) same real-time rule for both sides or declare offline, fix ASIC clock and static rule; (5) halt/hold during
the critical path, snapshot latch; (6) write-back: all 16 bits unless latched, parallel vs serial, permutation routing;
(7)-(8) gate per draw, exponential gaps; (9) R_E as ratio of totals per draw; (10) exact-filter matrix traffic and
tolerance; (11) marginal estimate on both sides; (12) scope of the claim; (13) new ranges entries.
Rough check by the reviewer: H propagation about 1-400 nJ/obs vs digital PF about 1-4 nJ/obs at the P4a per-update
range, so the comparator and timing rules decide.
-> v2: all 13 taken; time made a reported quantity (offline comparison on both sides), gate dropped.

## v2 (abdf075d9)
Separate Claude: revise first, 9 changes: (1) cell kernel not exact at finite tau/tau_c (memory tau_c/(tau+tau_c),
bias settling) -> explicit model and accuracy run on a fixed grid; (2) tau = 3 tau_c favours H on energy, not a
"lowering" secondary; (3) D1 precision as a number with a fixed-point accuracy run; (4) D2 = same kernel; (5) RNG unit
is per sample incl. LUT, Poisson method fixed; (6) engine count ill-posed -> fixed; (7) halt-window static energy,
snapshot interconnect, no dead fraction; (8) exact filter word width, loose-tolerance procedure; (9) denominator per
draw, new range entries. Rough check: H about 25 nJ-7 uJ/obs vs D1/D2 a few nJ/obs; R_E above 1 likely.
Gemini: revise first: (a) per-cell rate unit (checked: H1 per-site rate is k0, so k0 = 1/tau is right; units stated
explicitly in v3); P4a calibration failure was about tail probabilities, rail range a device assumption; H-side halt
energy, neighbour fan-out, index broadcast; D2 overhead bundling; exact table resident vs streamed; latency note in
the below-1 branch; section 9 wording.
ChatGPT: could not open the pinned raw files; v3 sent as text.
-> v3: all taken.

## v3 reviews (2026-12-31, 56af63cf3) -> v4
All three: revise first.
- Separate Claude (9 changes): cell rate is k0_eff = 1/(tau + tau_c), not 1/tau (only the lag is a kernel error);
  fix the sampler rate form (constant total rate) and state tau_c = attempt_time is conservative; accuracy protocol
  (4 replicates, ideal control, monotone r*, include halt/restart); define T_halt and the gated settle; per-event
  dynamic cell energies; RNG double counting (LUT-inclusive figure; D2's threshold uniform); 1-engine secondary favours
  H, drop; D1 precision ladder; E is float64 in the code, label 32-bit as favouring E.
- ChatGPT (5): free-running Poisson clock is not shown by arXiv:2412.10317 (device assumption or rearming circuit);
  tau_c from transition rates; missing terms (halt duration, settle, gate energy, event energies, gateable split,
  resampling uniform both sides); resampling is a gather with fan-out, and write-back must also set the sampler state;
  E's ASIC architecture, D2 ASIC only, FPGA architecture; selection on the evaluation seeds (validate on independent
  seeds); wording on the 2017 device and on exact-filter scaling.
- Gemini (4): basis of r* selection; T_halt missing; static rule for E and FPGA; 256 KB vector wording.
All taken in v4: k0_eff mapping in sections 2, 4, 5; sampler model and device assumptions labelled; two seed sets
(selection 201-224, confirmation 101-124, the rule can only make the choice stricter) for r*, D1 precision and E
tolerance; ideal control; grid adds tau/tau_c = 1; full E_H formula with T_halt, settle, gating, event energies and
T_wall; gather crossbar; sampler and latch both written; ASIC/FPGA architectures for D1 and E, D2 ASIC only;
uniform cost per bit at the LFSR figure with lookup and compare as ops; 1-engine dropped; static_W not scaled
(conservative for H); 2017 and 1 ns cases reported only; exponential-in-L^2 wording.

## v4 review, separate Claude (2c0d6d3dc) -> v4.1
Revise first, 5 changes, all taken: uniform charged once per sample (per-bit charge reported only); sMTJ-chip
fraction_of_dynamic on all of H's on-chip dynamic terms; Arrhenius alternative reworded as a different kernel;
ideal control on both seed sets, monotone rule after confirmation, seeds 201-224 defined; N = 256 secondary is H at
256 against the N = 128 denominator. Its other checks of v4 (E_H formula complete, no double count; two-seed rule
sound) passed.

## v4.1 reviews (20816f30f) -> v4.2
- Separate Claude: proceed as is; settled Singh et al. 2024: "per random bit" = one p-bit sample (one 32-bit word per
  1 GHz cycle; PDF p.7, suppl. XV.B p.24).
- ChatGPT, revise first (5): sampler telegraph transition energy; T_halt overlapped the settle; r* must not be moved
  using the counting seeds; E with no passing tolerance must not be eligible at that accuracy; E memory bandwidth.
- Gemini, revise first (4): lock r* before the counting seeds; T_halt computed from counts before the draws; settle
  counted once; record the Singh unit check.
All taken in v4.2: E_sampler_transition term and count; T_halt excludes the settle; separate confirmation seeds
225-248, r* (and D1 precision, E tolerance) locked before seeds 101-124, whose accuracy is descriptive only; E tolerance
grid includes 1e-13 in 32-bit, else float64 reference; E lanes take one nonzero per cycle from banked v (65,536 x 17 /
lanes cycles per term); Singh unit recorded.

## v4.2 reviews (27a766e5e) -> v4.3
- Gemini: proceed as is.
- Separate Claude, revise first (3): ideal-control failure on new seeds is not a code fault (code check on 101-124
  against stored H1 PF; fallback N = 256 fixed now); float32/float64 energy entries and 1.5 MB buffers; T_halt write
  time is sampled. Confirmed the E bank model is conflict-free with block banking (permutation network for low bits).
- ChatGPT, revise first (4): overhead fraction on E_sampler_transition; confirmation set must not select (lock on
  201-224, failure on 225-248 = not eligible); float64 E architecture; bank mapping shown conflict-free.
All taken in v4.3.

## v4.3 review, separate Claude (b0701f8ba) -> v4.4
Revise first (3), all taken: D1/D2 exclusion by the confirmation set cannot favour H (R_E also with D1/D2 at the
locked rung, verdict uses the larger); wording (section 10 stop rule, code-check exemption from the lock, N = 256
secondary dropped under the fallback); code check is distributional against the stored H1 N = 128 intervals.

## v4.4 reviews (e0e66de53) -> v4.5
- Separate Claude: proceed as is.
- ChatGPT, revise first (4), all taken: everything parameterised by N so the N = 256 fallback is costed
  consistently; E traffic matches the 17-class schedule (17 v reads per state, one write, fused accumulation);
  sampler transitions counted from the simulated process (stationary formula only as a check); code check is a
  paired bootstrap of the median difference that must lie within +-0.02.

## v4.5 reviews (314f316a2) -> v4.6
- Separate Claude: proceed as is (calibrated the +-0.02 code check: about 0 false failures, detects shifts of about
  0.013-0.015; suggested a simulator unit test, added).
- ChatGPT, revise first (2 bookkeeping): write the E_H equation, T_halt lanes and D counts in N; make E's traffic
  depend on word width (w = 4 or 8 bytes). Both taken in v4.6.

## v4.6 (67de65428): design frozen
ChatGPT: proceed as is ("approval of the plan's internal accounting, not validation of the unmeasured device
assumptions"). Separate Claude: proceed as is (v4.5; v4.6 is bookkeeping only). Gemini: proceed as is (v4.4; later
changes bookkeeping only). Design frozen at 67de65428. Next: ranges file review, then show the plan to the owner.

## Ranges review
- Separate Claude: v0.2 revise (joint write rule tied to the thermal sMTJ draw, pages, I50/50 note, unused P4a
  entries, plan ref); v0.3 revise (bounds 2.2e-14 to 2.7e-11 J, old text, joint sentence); v0.4 freeze as is.
- ChatGPT on v0.4, revise first (4): 2 x comparator static explicit in the plan; measured 14-20 uA current case;
  routing factor must cover a multicast gather (13 is a permutation bound); low event energies must include the
  sense-node swings. All taken in v0.5 (gather factor 7-128 with a mux-tree/broadcast architecture, permutation
  factor 1-13 for E only; measured-current secondary; event lows raised to 1 fJ and 3 fJ). Plan text clarified
  (no design change).
- Gemini on v0.4, revise first: 1x/2x comparator (now 2x in plan and file); E_latch_drive scope stated (neighbour
  routing only); routing, uniform and scale-factor entries are present (Gemini saw a truncated copy); g = 1000 noted
  as an unmeasured design choice. Taken in v0.6.
- Separate Claude on v0.6, revise (3): gather factor length-based 8-30 (log2 N + 1 to 2 sqrt(N) + log2 N), gather share reported; plan status line consistent; added secondary named as an addition. Taken in v0.7.
- ChatGPT on v0.7, revise (1): charge mux and broadcast-buffer switching energy of the gather separately from wire length. Added routing_factor.gather_logic (0.5-5 fJ per bit per stage, log2 N + 2 sqrt(N) stages). Gemini on v0.7: freeze as is. Separate Claude on v0.7: freeze as is.
- ChatGPT, revise (1): define 'bits moved' for gather_logic. Now explicit: 16N x N fan-out buffer toggles plus 16N x log2 N mux-stage toggles; parent indices point to point (N x log2 N bits, wire term only).
- ChatGPT, revise (1): all mux nodes, 16N(N-1), as the all-nodes bound. Taken.
- ChatGPT, revise (1): mux-node energy anchor. E_stage_per_bit high raised to 15 fJ (three gate-equivalents), labelled assumed.
- ChatGPT: after the upper-bound text fix (7.8 nJ at 15 fJ), freeze as is. Gemini and separate Claude: freeze as is. Ranges FROZEN v1.0.

## OSF registration text (12-31, before any selection/count/energy result)
- Separate Claude: code review round 1 (E renormalisation must-fix), round 2 (6 must-fix; M1, M2 withdrawn after checking the frozen ranges text), round 3 OK; OSF text round 1 "fix first" (8 fixes), round 2 "enter as is".
- ChatGPT round 1 "fix first": replace seen seeds 201-203; float64 PF digital work costed at 16-bit; state that data generation began before registration. Round 2 (code 89292bcc2, text 90933e317): "enter as is".
- Gemini round 1 "fix first": label the independent device draws as a departure; empty denominator case; verify the commit claim; capped tolerances. Round 2: "enter as is".

## Result review (2026-12-31)

Write-up plans/phys/RESULT_P4b_1231.md, first draft bcf74eb22.
- Separate Claude (checked every number against the outputs and code): accept after fixes. Must-fix: the D2-literal line is an energy (0.31 mJ), not an R_E. Should-fix: 89% is a sum of median shares; P_on is more than bias; break-even medians come from different draws; 1 ns gives only parity; about twice as many clock events; T_halt numbers; name the second resume commit. All applied (af4430913).
- ChatGPT: accept after fixes, no must-fix. Should-fix: label the ASIC as a modelled comparator; add confirmation numbers to reading 1; 1 ns operating point not demonstrated; define the P_on / residual split; soften reading 4 (descriptive, not an effect of hybridization); repeat the chronology. All applied. Next step: do not start P2 on H1; do not tune the 1 ns case into a primary; validate dominant device assumptions (tau_c, bias current, peripheral circuits); if continuing, pick a task where sampling is the bottleneck, against a strong conventional sampler, preregistered.
- Gemini: accept after fixes. Could not fetch the write-up (number check done by the separate Claude); keep the 1 ns line as reported-only; note whether seed order enters the lock hash (it does not; rows are sorted by seed; added). Next step: stop forcing hybrid sMTJ PFs on small Ising lattices; move to regimes where digital methods are intractable, or drop the line.

## Report review (report/phys/report.md, 2026-12-31)
- Separate Claude, round 1 (c57a2165a): must-fix per-update energy (about 20 pJ per update, 100 pJ per sampler transition vs about 3 pJ digital); map scaled the pin current (fixed); gather is shared and conservative, so the parity floor is a model property; P4a "attempts"; counts reproduction wording; references. Round 2 (7c5502233): accept; cite Glauber/Gordon/Doucet in text (done).
- ChatGPT, round 1: must-fix "lowest median on the explored grid", shared gather favours H, scaling convention explicit, comparator D1 53% / D2 47%; should-fix H1 bounded, softer section 1, references. Round 2: accept after one fix (Aadit throughput: 1e12 at one million p-bits, 2.53e12 at 50,653) and two clarifications (Sidi El Valli is an actuated MTJ; mention the pin-current rerun). All applied.
- Gemini, round 1 (full text pasted): must-fix Summary vs section 6 on the gather; references. Round 2: accept as is.

## Wording check of README text and report §5.4 (2026-12-31, request consult_wording_1231.txt at da5b8d5d6)

- Separate Claude: fix first; applied in da5b8d5d6.
- Gemini: fix first (four phrasing tweaks; no claim issues). Applied: drop the repeated "exact"; state that the gather cost is charged to both sides; secondaries described with the registration's wording ("can only lower the verdict"); the two extra cases are "reported descriptively, not used for the verdict".
- ChatGPT: fix first. Applied: "had a normalized error within 10% of the exact-to-prior gap"; "lower-cost approximate filters"; "modelled median energy"; denominator is the cheaper of two digital PFs chosen per draw; "all five tested values of τ/τ_c"; "Under the registered decision rule ... no modelled energy advantage"; the 2 ns and 35 ns figures are stated as grid results; the near-parity result depends on the gather assumption; "all cell-energy estimates"; the sensor-score difference stated as a comparison, not a cause; "all locked settings"; "modelled energies"; the exact filter "must update all 2¹⁶ states"; "a device from a 2017 measurement"; kernel attempts "in the cost model"; cells draw static power "while the network runs". The same phrases in the report summary and §6 were changed to match. Not applied: "Separate study" instead of "Separate line" (kept for consistency with the other README sections).

## Zenn article review (zenn-21, 2026-12-31)

- Separate Claude (2d7a0faa5): fix first. Numbers all match. Fixed: time-mapping sentence was inverted (also clarified in report §5.1); cite Gordon/Doucet; caveat on the map bullet; 89% is a share of energy; standard terms (厳密なフィルタ, 予測ステップ, レート, 緩和, 副次解析, 観測されないサイト, etc.). Not applied: Aadit title "one million" (the arXiv API title uses "1,000,000").
- Gemini (ba25abd76): fix first. Applied: コストモデル, サンプル instead of 抽選, ギャザー配線, direction of the secondaries stated, why E was cheapest in P4a, 24,085 as realized Poisson arrivals, frozen commit hash.
- ChatGPT (ba25abd76): fix first. Numbers match. Applied: p-bit switches between 0 and 1 (not "between"), H1 stated as median Δ/G ≤ 0.1, denominator includes D1 and D2 in the summary, secondaries as unfavourable to the hybrid, the two restarts, the first map version with pin current scaled, AI disclosure aligned with the report, 対象系 instead of 世界, and other phrasing.
