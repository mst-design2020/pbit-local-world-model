# P4a plan reviews
## Round 1 (v1, separate Claude, 2026-12-31): revise then proceed
Required: (1) sMTJ energy is static power x time, not events; (2) accepted moves are not updates, count attempts at the
fastest rate; (3) drop the Gray-code encoding; (4) J_fwd cannot be counted bit-for-bit, forward samples dominate;
(5) missing cost items (fan-out, pulse bias programming, likelihood, RNG, counters, smoothing); (6) A2 at N~8 used the
R3 readout and other landscapes: re-run on 61-84 with a histogram readout; (7) exact filter by the cheapest
realisation (eigenbasis); (8) symmetric stop rules, Monte Carlo combination, default for the middle band, fix encoding
and u in advance; (9) define chip time; (10) literature fixes (2503.10302 misattributed); (11) narrow the claim.
All taken into v2.
## Round 2 (v2, ChatGPT and Gemini, 2026-12-31): both revise then proceed
ChatGPT: comparator selection rule; sMTJ power with drivers/duty cycle/variation; define chip time; FPGA whole-device
power, not per bit; Horowitz is op-level, add system range; probe fan-out/routing overhead; accuracy rule (median vs
landscape fraction); literature interpretation (throughput is not energy; Singh is transistor-level); correlated MC
draws, label measured/projected/assumed; feasibility gate; conditional conclusion language.
Gemini: split chip time by chain role (forward samples have no pulse); synapse/coupling cost for one-hot; feasibility
gate on the favourable branch; verify ranges with page citations; A2 as the iso-accuracy denominator if cheaper; note
the P1d narrow pass.
All taken into v3.
## Round 3 (v3): Gemini proceed as is (verify ranges before freezing); ChatGPT revise then proceed (4); separate Claude revise then proceed (8)
ChatGPT: parallel vs reuse of 1,024 chains; synapse accounting without double counting; observation-gap reference
including init/programming/settling/readout; update this log.
Separate Claude: fix device dynamics (uniformization at the true largest rate, e^15 spread from ECLIP) and the one-hot
neighbour move; freeze ranges as numbers with citations before counting; same accounting boundary (sMTJ controller,
clock, leakage); add a projected digital ASIC exact filter; restate feasibility gate as rates; secondary results can
only downgrade, must survive no power gating; middle-band decision recorded now; fixed A2 N grid, optimal proposal
charged at exact-filter cost.
All taken into v4. Still open by design: the numeric ranges file (results/phys/p4a_ranges.json) is built, cited and
reviewed before any count.
## Round 4 (v4): ChatGPT revise then proceed (4); separate Claude revise then proceed (5)
ChatGPT: edge power times chain time; forward generator's rate shown equal to free; one dead-time convention; optimal
proposal outside the selection. Separate Claude: one device clock T = Lambda t / f with Lambda per chain and segment,
pulse speed not a free parameter; attempts to device action (logit(Q/Lambda) biases, 31 writes); devices per chain
(32 cells + 31 pair units) and a pessimistic single-flip secondary; remove "forward samples dominate"; ordering.
All taken into v4.1.
## Round 5 (v4.1): separate Claude revise then proceed (4)
Leftover clock block removed (one dead-time convention); attempt rule made a valid uniformization (one categorical draw
left/right/stay at the active cell, one write sets both directional biases); per-bit schedules removed; feasibility gate
aggregation fixed (max over members per observation, median over observations and landscapes, fraction failing; the
ratio is device-independent except settling). Taken into v4.2.
## Round 5b (v4.1): ChatGPT revise then proceed (3)
Forward-sample initialisation settling enters chip time and the gate; full critical-path latency reported (parallel vs
sequential steps); secondaries reported as sensitivity results, downgrade-only kept for this plan's verdict as a
conservative convention (reconciles ChatGPT with the separate Claude). Taken into v4.3 together with round 5.
## Round 6 (v4.3): separate Claude revise then proceed (4, no redesign)
Settling term T_set added to the energy formula (dead-time fraction = per-attempt only, per-write settling separate);
no-power-gating case powered for the critical-path latency; A2 ineligible if no grid N qualifies; header reviewer
counts corrected. Taken into v4.4.
## Final (plan design)
ChatGPT: proceed as is on v4.3 ("freeze; no further methodological cycle; review the numeric ranges separately").
Gemini: proceed as is on v3. Separate Claude: the 4 round-6 items (bookkeeping, no redesign) are in v4.4.
Plan design frozen at v4.4 (this commit). Next gate: results/phys/p4a_ranges.json with page/table citations, reviewed
by the three reviewers before any count.
## Ranges file reviews (results/phys/p4a_ranges.json)
R1 (separate Claude, v1): split thermal vs actuated sMTJ, readout arithmetic, citation pages, label x10 assumed, drop unverified Horowitz numbers, overhead cap and absolute static term, missing parameters. -> v2.
R2 (separate Claude, v2): thermal fluctuation time ~us for demonstrated circuits; ASIC op low end 3 fJ; no double-counted links; shared overhead draws. -> v3.
R3 (ChatGPT, v3): 2 fJ is read energy, model bias/driver power separately; 1 ns speculative only; itemise pair-unit power, add break-even P_edge*; architecture-specific ASIC overhead (paired as secondary); actuated cycle has two pulses; UCIe only a stress case; record plan commit.
R3 (Gemini, v3): constants in the file; conventional FPGA energy rule; point draws flagged; overhead scope; Horowitz not a source.
-> v4. Deviation: plan section 3 names Horowitz 2014; it is not used for numbers.
R4 (separate Claude, v4): reads once; simultaneous two-unit read; E_read per junction; actuated dead time; label. -> v5, v5.1 (actuated rule).
R4 (ChatGPT, v5): two coherent readout scenarios (PCSA primary, constant current secondary); attempt time inferred, 2017 device as secondary; bias mechanism via V_IN; correlation/whitening (primary optimistic, XOR4 secondary); actuated 1.6 pJ primary, read pulse energy assumed; ASIC boundary as in the frozen plan (shared primary, architecture-specific secondary). -> v6.
R5 (separate Claude, v6.1): primary bias-path power undefined -> continuous bias_current x V_supply (series NMOS-MTJ, Singh Fig. 1), separate constant-current case dropped. -> v6.2.
R5 (Gemini, v6.2): secondary direction wording; actuated wording; gated leakage scope. -> v6.4.
R5 (ChatGPT, v6.1/v6.3): agrees continuous bias power must be charged; probability-to-voltage calibration with both DAC tails and rail check; low-current sensitivity; version label. "After these three corrections, freeze and proceed to the calculation." -> v6.5.
R6 (separate Claude, v6.5): calibration check must not add a hard-fail condition outside the frozen gate; floor should come from V_IN quantisation. -> v6.6: calibration is reported only (rail check and quantisation error), descriptive; recorded here as an addition to the frozen plan that does not change any reading rule.
## Ranges frozen
Gemini: proceed as is (v6.5). ChatGPT: freeze after its three v6.3 changes (all in v6.5). Separate Claude: its two v6.5 points in v6.6.
Frozen ranges file: results/phys/p4a_ranges.json at commit f35d0680152ed2ec77843597ee6461aa5585d6e4 (v6.6), for plan v4.4 (f9be5c8eb).
Nothing in that file changes after counting starts.

## Result review 1 (separate Claude) on 503c5c24f — reject as written
Blocking: Lambda was computed as -diag(Q).max() (the smallest exit rate) in p4a_count.py. Also: gate aggregation and
settling, critical-path steps, actuated t_crit, FPGA whole-platform, departures to label, break-even outputs,
M-scaling, calibration check. All fixed in 83b74d5c6; counts and energy rerun once. The first run is kept in history
(503c5c24f) and stated in the result's revision note. Reading unchanged (stronger): R_E 89 -> 4.7e4, gate 5.4 -> 11.9.

## Result review 2 (separate Claude) on fcb98ef1a — accept after fixes
Fixes applied: forward-sample check wording; FPGA secondary by the frozen per-update rule (7.9e3) with the
whole-platform case as a labelled departure; calibration check (V_IN outside the rails for the smallest q);
shortest interval by median; 2017 interval; tail wording; reuse wording; exact-filter op count; three small
departures. Reading unchanged.

## Result review (ChatGPT, Gemini) on c2409244f — both accept after fixes
ChatGPT: independent device draws vs plan section 6 joint draws (labelled as departure; joint-draw sensitivity added,
medians 4.2e4); break-even per attempt relabelled a ceiling; json field names for mean vs median chip time; calibration
makes the estimate conditional. Gemini: field-name mismatch; negative break-even explained; calibration check listed
as a departure; comparator ops included; FPGA departure vs frozen rule explained. All applied; reading unchanged.

## Final (b246fcca6): ChatGPT accept (no blocking issues), Gemini accept (none). Separate Claude: accept after fixes, all applied.
