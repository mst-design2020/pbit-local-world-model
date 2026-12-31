Review request (P4b, same study as before). Masaya decided to preregister P4b on OSF before any selection, count or energy result is opened. The plan v4.6 and ranges v1.0 you accepted are unchanged. The analysis code is now frozen (commit 670649a65); a separate Claude reviewed it in three rounds (fixes: E renormalisation in fixed point, fallback wiring, the larger-R_E rule only after a confirmation failure, the D2 per-update entry taken as the whole update, time numbers, an operational reading-band rule). Below is the full text to be entered in the OSF Preregistration template, field by field. Please check: (1) is the "known before registration" disclosure complete and honest; (2) is every rule operational, with no room for choice after results are opened; (3) are the declared clarifications and departures acceptable, or does any of them favour the p-bit side; (4) any overclaim or nonstandard term. Answer "enter as is" or "fix first" with the fixes.

# OSF P4b entered text (fields in order)

## title
Modelled energy of a hybrid particle filter with latched stochastic magnetic tunnel junction cells against digital particle filters and the exact filter on a partially observed Ising field

## desc
Second registration in a line on probabilistic-bit (p-bit) hardware for sequential inference, following osf.io/87w5x (H1). H1 found that on an L = 4 periodic Ising field with continuous-time Glauber dynamics, observed at 4 sensors through a binary symmetric channel (q = 0.05) at Poisson times (rate 0.5), a bootstrap particle filter (PF) with N = 128 reaches the exact filter's accuracy within 0.1 of the exact-to-prior gap, while mean-field and 2x2 block filters do not. This study is a model-based energy estimate, with no measured hardware. It asks: on the same world, with the same accuracy rule, is a hybrid PF cheaper in energy than the cheapest eligible conventional filter? In the hybrid PF, the propagation between observations runs on networks of latched, Poisson-clocked heat-bath cells built from thermal stochastic magnetic tunnel junctions (sMTJs), and weighting and resampling are digital. The comparators are a fixed-point digital PF (CPU, FPGA, 7 nm ASIC), the same PF kernel on a digital p-bit ASIC priced by a per-update energy, and the exact filter by uniformization. Plan, frozen numeric ranges and frozen code: github.com/mst-design2020/pbit-local-world-model, branch claude/project-thread-w2pgdo, commit 670649a654ce05f2d90bf1d723a41cfe193c0bb0 (plans/phys/PLAN_P4b_v4.md v4.6; results/phys/p4b_ranges.json v1.0).

## 00
One question (no direction claimed): on the H1 world, is R_E = (modelled energy of the hybrid filter H over all observations of world seeds 101-124) / (energy of the cheapest eligible conventional filter over the same observations) below 1, between 1 and 10, or above 10? Both sides must meet the same accuracy rule (median Delta/G at most 0.1 on both the sensor score and the hidden-site score). Readings fixed in advance (plan section 8): above 10 = no energy case for H on this world; 1 to 10 = not favourable on this world, and the next study is a larger world; below 1 = a model-based energy advantage over the tested comparators on this world, under the section 2 device assumptions, and the next study in the line (P2) may start on this world. Cell design (fixed): each site is a cell with a free-running clock sMTJ (Poisson events, mean interval tau), a telegraph sampler sMTJ (rates p/tau_c and (1-p)/tau_c, p = sigmoid(2 beta h), h = sum of the 4 neighbour latches) and a latch that captures the sampler at clock events. With fixed neighbours this is the H1 heat-bath kernel at rate 1/(tau + tau_c); the only kernel error is the lag after a neighbour changes.

## 01
Known before registration (all on the repository at the commit above):
(1) The simulator unit test passed: with fixed neighbours, the latch update rate is within 1% of 1/(tau + tau_c) and the sampler transition rate within 1% of 2p(1-p)/tau_c at every grid ratio (results/phys/p4b_unit_test.json).
(2) The code check passed. This is the ideal control (Poisson clocks with fresh heat-bath draws) on seeds 101-124 against the stored H1 PF at N = 128, using a paired bootstrap 95% interval of the difference of medians. Sensor: 0.052 vs 0.050, interval [-0.004, 0.005]. Hidden: 0.068 vs 0.072, interval [-0.009, 0.001]. Both lie inside the margin of +-0.02 fixed in the frozen plan (v4.5 onward) (results/phys/p4b_codecheck_result.json). These are the only results on seeds 101-124 so far. The H1 results on these seeds are public (osf.io/87w5x).
(3) Results seen on selection seeds 201-203, before registration. (i) Timing test, run once on seed 201 (one replicate, N = 128, code at commit f7ddd868b). Sensor / hidden Delta/G: ideal 0.052 / 0.075; cells at ratio 1: 0.115 / 0.097; cells at ratio 100: 0.073 / 0.086; D1 at 12 bits: 0.069 / 0.081; H1 PF: 0.057 / 0.064; E in 32-bit fixed point at 1e-4: about 0.0001 / 0.0000. The E value predates the renormalisation fix. (ii) Code review check on seeds 202 and 203 (4 replicates, same commit). Ideal: 0.046 / 0.085 and 0.053 / 0.064. Cells at ratio 100: 0.061 / 0.097 and 0.053 / 0.071. H1 PF: 0.062 / 0.097 and 0.049 / 0.065. After these were seen, the reviewer's code fixes were made at the reviewer's request: E renormalisation after each propagation, uniformization rates rounded to the 2^-32 grid, the renewal clock running during the settle, and an asymmetric-clock run added. The fixes were made at commit 489afbc96. They changed no selection rule, gate, grid or seed set.
(4) The energy script was run only on synthetic counts made up for a smoke test, not on any real count.
(5) The selection and confirmation runs (seeds 201-248) started before registration, from commit 489afbc96, whose accuracy code equals the frozen commit (the later commits changed only the counting, selection-analysis and energy scripts and the per-observation counter output of the cell simulator, which the selection run does not use). They write raw per-seed outputs only. No selection, confirmation, count or energy result has been computed or opened. Analysis starts after registration.
Earlier studies in this line: P4a (not registered, commit-frozen) estimated a different, non-hybrid design on a different task (the P1 landscape world) and found it far more costly (median R_E about 4.7e4); that figure is not for this world; H1 is registered.

## 02
Computer simulation and a model-based cost estimate; no human or animal subjects. Plan, numeric ranges and all analysis code are frozen before any selection, count or energy result is computed; each analysis step is run once, in the order below.

## 03
Simulation and cost model. World: the H1 primary world (L = 4 periodic Ising field, J = 1, h = 0, beta_c, continuous-time Glauber dynamics; 4 sensors, q = 0.05, observation rate 0.5, T = 2,000). Filters, all at N = 128 unless the fallback applies: H (the H1 bootstrap PF with propagation replaced by an exact event-driven simulation of the cell networks: clocks, telegraph samplers with lag, latches, write-back that pins both sampler and latch, then a settle of 3 tau_c with clocks gated); D1 (the H1 PF with its random-site clock in fixed point: 12-bit, then 16-bit, then float32 thresholds and uniforms, with the Poisson count per gap by inversion); D2 (the D1 kernel on an ASIC, priced by a per-update entry); E (the exact filter by uniformization on 2^16 states, in emulated 32-bit fixed point at tolerances 1e-2 to 1e-10 and 1e-13, or float64 at 1e-13 as the fallback). Energy: per-observation formulas of plan section 5, with 10,000 log-uniform draws over the frozen ranges (results/phys/p4a_ranges.json, results/phys/p4b_ranges.json v1.0).

## 04
No randomization of units. All world seeds, filter replicate seeds (100 x world seed + replicate) and the Monte Carlo seed (20261231) are fixed in advance.

## 05
All data are generated by the frozen code (code/phys/p4b_*.py with code/phys/h1.py); the external numeric inputs are the two frozen ranges files with page-cited sources and labels (measured / projected / assumed).

## 06
Selection seeds 201-224, confirmation seeds 225-248 and counting seeds 101-124 (24 each), with 4 filter replicates per seed. There are 10,000 range draws.

## 07
24 seeds per set, as in H1. No power analysis: the gates are preregistered point-estimate rules (medians), and bootstrap intervals are reported.

## 08
One run of each step, in this order: p4b_accuracy.py select (started before registration from commit 489afbc96 and still running at registration; raw per-seed outputs only); p4b_select.py lock (reads 201-224 only, stores a hash); p4b_select.py confirm (225-248); p4b_count.py; p4b_energy.py. Interrupted jobs are rerun with identical seeds. Stop rules (plan section 10): no ratio passes on 201-224, or the locked ratio fails on 225-248, means H is not eligible; stop and report. The ideal control failing on 201-224 or 225-248 triggers the N = 256 fallback once (H, D1 and D2 at N = 256, the whole selection repeated; E unchanged); if the ideal control also fails at N = 256, stop. The counts must reproduce the stored H1 outputs exactly; otherwise stop and fix the counter.

## 09
Selection knobs: tau/tau_c in {1, 3, 10, 30, 100}; D1 precision rung {12, 16 bit, float32}; E tolerance. The cost model's draws are not a manipulated variable.

## 10
Accuracy: H1 sensor score (mean predictive log-loss of the joint sensor reading) and hidden-site score (mean posterior-marginal log-loss of the true spin at non-sensor sites). Counts per observation: gap; H clock events, latch changes, sampler transitions (propagation and settle), slots rewritten, Hamming bits; D1 attempts (sum and slowest particle); E uniformization terms. Energy per filter and platform; time per observation.

## 11
Delta/G = (L - L_exact) / (L_prior - L_exact) per world seed, with losses per observation and the 4 replicates averaged before the ratio (H1 rule). R_E = total energy of H / the per-draw minimum over the eligible {D1: CPU, FPGA, ASIC; D2: ASIC; E: CPU, FPGA, ASIC}.

## 12
No statistical model. Medians over seeds with bootstrap 95% intervals (10,000 resamples, seed 20261231); R_E median and 5-95% over range draws.

## 13
None beyond the indices.

## 14
Accuracy pass: median Delta/G at most 0.1 on both scores. r* is the smallest grid ratio that passes on 201-224 and above which every larger ratio passes; it is locked, then tested once on 225-248. D1's rung is the first that passes on 201-224, locked, then tested on 225-248. If it fails there, D1 and D2 are not eligible, R_E is also computed with them at the locked rung, and the verdict uses the larger R_E. If no rung passes on 201-224, D1 and D2 are not eligible and this larger-R_E rule does not apply. E's tolerance is the largest passing on 201-224, locked, then tested on 225-248, scored against the float64 exact run with the same rule. If no 32-bit tolerance passes on 201-224, or the locked one fails on 225-248, E is costed as float64 at 1e-13. Verdict: the band of the verdict R_E median (above 10 / 1 to 10 / below 1), moved to the less favourable band if the median of any secondary that can only lower the verdict falls there. The secondaries are: clock dwell asymmetry 1:2; measured bias current 14-20 uA; H at N = 256 against the N = 128 denominator (dropped under the N = 256 fallback); and D1 with one packed uniform word per attempt.

## 15
All seeds are included; no exclusions.

## 16
No missing data expected; interrupted jobs are rerun with the same seeds before analysis.

## 17
Reported only, not used for the verdict: accuracy on 101-124 (descriptive); the 2017 measured device (tau_c only changed) and 1 ns speculative cases; Hamming-count write-back; an FPGA p-bit test bed; the cost shares of H (including the gather); the break-even P_on at R_E = 1 and the fraction of draws where it cannot be reached; time per observation and the largest observation rate each side can process (plan section 6); the comparators with the ASIC-filter chip overhead; a joint device-draw sensitivity; and D2 under the plan's literal reading.

## 18
Declared clarifications and departures, fixed before any result: (a) device-group numbers are drawn independently, as P4a's code did, although plan section 5 says "drawn jointly"; a shared-quantile joint sensitivity in both directions is reported. (b) The D2 per-update entry is taken to include the neighbour sum, the RNG compare and the state update, so those ops are not charged again; the literal reading is reported. (c) The packed-uniform D1 secondary is added to the plan section 7 list. (d) Weights, likelihood, normalisation and resampling run in float64 in all PF simulations and are costed at 16-bit fixed-point op energies on both sides. (e) Edits made in the ranges review after the design freeze and before any result: 2 x comparator static per cell and the multicast gather architecture (clarifications), and the measured-current secondary (an addition). (f) The reading-band rule in the inference criteria spells out the plan's phrase 'applied in that direction only'; it was added at code freeze. (g) On the 2^-32 grid, tolerances 1e-10 and 1e-13 cannot be reached and run to the series cap. No measured hardware: every cell figure is conditional on unmeasured device assumptions (equal dwell rates of the clock sMTJ, a rate-tilted sampler with a constant total rate, an exact sigmoid bias, pinning by a current step at a fixed tilt g = 1000 (cell_write rule), and ideal spread and couplings).
