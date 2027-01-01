# Modelled energy of stochastic-MTJ p-bit hardware for particle filtering on a small partially observed Ising field

Masaya Kato (independent researcher, M.S.T. Design, Saiki, Oita, Japan; ORCID 0009-0001-6803-654X)

Technical report, 31 December 2026 (sections 7b–7d added 1 January 2027)

## Summary

We asked whether probabilistic bits (p-bits) built from thermal stochastic magnetic tunnel junctions (sMTJs) could run a sequential inference task with less energy than conventional digital hardware at the same accuracy. The task is filtering a 4 × 4 periodic Ising field that evolves by continuous-time Glauber dynamics and is observed at four sites through a noisy channel.

- **H1 (preregistered, osf.io/87w5x).** A bootstrap particle filter (PF; Gordon et al. 1993; Doucet et al. 2001) with N = 128 particles has a normalized error within 10% of the exact-to-prior gap. Mean-field and 2 × 2 block filters do not (the block filter fails narrowly, on one score). Among the filters tested in this setting, the PF is therefore the reference method for a hardware comparison.
- **P4b (preregistered, osf.io/3ymfd).** A hybrid PF in which an sMTJ-cell network performs the particle propagation between observations, while weighting and resampling stay digital, meets the same accuracy rule. Under a cost model with frozen, page-cited parameter ranges, its modelled energy is a median of **22 times** (5–95% over parameter draws: 4.8 to 116) that of the cheapest eligible digital filter, a PF on a modelled 7 nm ASIC (the conventional fixed-point PF in 53% of draws, the same kernel on a digital p-bit ASIC in 47%). Under the registered decision rule, this means no modelled energy advantage on this world.
- **Why.** About 89% of the hybrid's energy is cell static power multiplied by the time the cells run. With correlation times around 1 µs, this comes to about 20 pJ per cell update (about 100 pJ per sampler transition), against about 3 pJ per digital kernel attempt on the ASIC, overheads included.
- **Post-hoc map (not registered).** Even with a 0.1 ns device and one thousandth of the cell power, the median ratio only falls to 0.94. At that point the remaining cost is dominated by moving resampled particle states into the cell networks. Our model charges the digital PF the same data-movement cost, which favours the hybrid, so near parity is the best case on the explored grid under this cost model, not a physical limit.

- **Follow-ups (commit-frozen, not registered; §7a–7c).** A voltage-tilted sMTJ read only at the sampling instant can make the probability-generating step cheaper than a random-number generator and comparator if the device is fast: about five times at k = 8 and τ = 8 ns (about two times against a C-2C DAC) and less than two times at k = 4. The 8 ns point combines the speed of one reported device with the tilt power of another. That step is a small part of an update. For sparse p-bit updates with 4 or 8 couplings, the whole-update gain over the primary all-digital p-bits (weights in registers, piecewise-linear or noise-and-sign threshold) is 1.35–1.5 times, and over the same analog sum with an ordinary random-number generator 1.25–1.44 times, short of the pre-set factor of two. In learning the sMTJ design uses more energy than the register-weight digital p-bit (ratio 0.83–0.89). In the modelled estimates for the specific tasks and designs of this study, and against the primary comparators, we did not find an energy gain of at least a factor of two from the physical device.
- **P2 stage 0 (commit-frozen, not registered; §7d).** When the Glauber rate switches unannounced between two values, a filter with one fixed rate comes close to the exact Bayesian filter: on the hidden sites the gain from adapting the assumed rate was at most 1.6% of the prior-to-Bayes improvement. By the pre-set rule no adaptive-speed method was tested.

None of this is measured hardware. All cell-energy estimates are conditional on stated device assumptions.

## 1. Background

A p-bit is a binary unit whose output fluctuates in time, with a probability of being 1 set by its input: p = σ(2βh). Networks of p-bits perform Gibbs (heat-bath) sampling in hardware (Camsari et al. 2017, 2019); sMTJ p-bits have been used experimentally, for example for integer factorization (Borders et al. 2019). A recent FPGA implementation ran one million p-bits across 18 FPGAs at 10¹² probabilistic updates per second; a separate 50,653-p-bit system reached 2.53 × 10¹² updates per second (Aadit et al. 2026, arXiv:2606.25313). sMTJs are a candidate physical device: a low-barrier magnetic junction whose resistance switches by thermal noise, with correlation times reported from nanoseconds to microseconds (e.g. Singh et al. 2024, arXiv:2304.05949; Adeyeye et al. 2025, arXiv:2412.10317). Stable junctions driven by voltage pulses are a different, actuated kind of stochastic MTJ with tunable dwell times (Sidi El Valli et al. 2025, arXiv:2509.13458); the cell model here assumes thermally fluctuating junctions.

Most p-bit work samples from a fixed distribution (optimisation, Boltzmann machine learning). Sequential inference differs: observations arrive continually, and the sampler must track a changing posterior. A particle filter is a natural target for p-bit hardware: in this world its propagation step is a continuous-time heat-bath process, and an sMTJ network can approximate such a process under stated device assumptions. In our search we did not find an energy comparison of such a hybrid PF against the same PF on digital hardware at matched accuracy. Nor did we find an estimate that charges the cost of writing resampled particles back into the devices. Hardware particle filters and their resampling architectures are well studied on digital platforms (e.g. Bolić et al. 2005); our comparators follow that line.

The motivation of this line of work is a design in which a language model handles input and output on a GPU, while an energy-based model sampled by p-bits handles deliberate checking and planning. Whether p-bits earn their place in such a design depends on energy at matched accuracy, which is what these studies estimate.

## 2. The world and the accuracy rule

- **World.** An L = 4 periodic Ising field with J = 1 and h = 0 at the critical inverse temperature β_c = ln(1 + √2)/2, evolving by continuous-time Glauber (heat-bath) dynamics (Glauber 1963) with unit rate per site. Four fixed sensor sites are read at Poisson times (rate 0.5) through a binary symmetric channel with flip probability q = 0.05, over T = 2,000 time units.
- **Scores.** The sensor score is the mean predictive log-loss of the joint sensor reading. The hidden-site score is the mean posterior-marginal log-loss of the true spin at the non-sensor sites.
- **Accuracy rule.** Per world seed, Δ/G = (L − L_exact) / (L_prior − L_exact). Here L_exact comes from the exact filter on all 2¹⁶ states, by uniformization, and L_prior from the prior with no observations. A filter passes if the median of Δ/G over 24 world seeds is at most 0.1 on both scores. The four filter replicates per seed are averaged before the ratio.

## 3. H1: which filter has to be beaten

Preregistered at osf.io/87w5x before any evaluation data were generated. Results on 24 seeds:

| Filter | Sensor Δ/G | Hidden Δ/G | Passes |
|---|---|---|---|
| Mean-field | 0.254 | 0.250 | no |
| Block filter (Boyen–Koller, 2 × 2) | 0.121 | 0.091 | no (sensor) |
| PF, N = 64 | 0.100 | 0.113 | no |
| PF, N = 128 | 0.050 | 0.072 | **yes** |
| PF, N = 256 | 0.027 | 0.040 | yes |

The block filter fails narrowly, on the sensor score only. With more frequent observations, cheap filters often pass: at observation rate 2, the block filter passes in 4 of 6 secondary settings. The world was chosen where they do not. Full result: `plans/phys/RESULT_H1_1231.md`.

## 4. An earlier design (P4a, commit-frozen, not registered)

Before H1 we estimated a design without digital weights (unweighted p-bit chains corrected by short likelihood pulses) on a different 32-site task. It needed about 6.6 million uniformization attempts per observation, mostly in pulses whose required rates spanned 13 orders of magnitude. It cost a median of about 4.7 × 10⁴ times the cheapest conventional filter. That result led to the hybrid design below: keep the physical sampler for propagation only, and do weighting and resampling digitally. The two studies differ in world, design and comparator, so their ratios are not a controlled comparison. Full result: `plans/phys/RESULT_P4a_1231.md`.

## 5. P4b: the hybrid particle filter

### 5.1 Design

Each of the 16 sites of each particle is a cell with three parts:

- a free-running clock sMTJ, whose transitions form a Poisson process with mean interval τ;
- a sampler sMTJ, a telegraph process with up and down rates p/τ_c and (1 − p)/τ_c, where p = σ(2βh) and h is the sum of the four neighbouring cells' latches;
- a latch that copies the sampler's state at each clock event.

With fixed neighbours, the latch then follows the heat-bath kernel at rate 1/(τ + τ_c). A world-time interval t takes chip time t(τ + τ_c). The only kernel error is the lag after a neighbour changes. After each observation, the digital side weights and resamples the particles and writes the chosen states back into the cells, pinning both sampler and latch. The cells then settle for 3τ_c with clocks gated.

The simulator is an exact event-driven (Gillespie) simulation of this specification. A unit test checks the implementation against the specification, not against devices.

### 5.2 Comparators and cost model

- **D1:** the same PF with a random-site digital kernel in fixed point (12-bit, 16-bit, float32), on CPU, FPGA or a 7 nm ASIC.
- **D2:** the D1 kernel on a digital p-bit ASIC, priced per update.
- **E:** the exact filter by uniformization, in 32-bit fixed point or float64, on CPU, FPGA or ASIC.

The denominator of R_E is, per parameter draw, the cheapest eligible option. Energies use per-observation formulas from the frozen plan, with 10,000 log-uniform draws over frozen parameter ranges. Every range carries a source and page and is labelled measured, projected or assumed (`results/phys/p4a_ranges.json`, `results/phys/p4b_ranges.json`).

The hybrid's energy has these parts:

- cell static power (sampler and clock bias, two comparators, input circuit, hold leakage) × the time the cells run;
- per-event energies (clock events, latch changes, sampler transitions);
- write-back of resampled states;
- the gather network that routes parent states to child cells;
- the digital weighting and resampling step;
- chip static power × wall time.

### 5.3 Procedure

The steps, in order, each run once:

1. Select τ/τ_c from {1, 3, 10, 30, 100}, the D1 precision and the E tolerance on 24 selection seeds.
2. Lock the choices.
3. Confirm them on 24 new seeds.
4. Count events on the 24 seeds of H1.
5. Compute energy.

Seeds whose results had been seen before registration were excluded and replaced.

### 5.4 Results

All five tested values of τ/τ_c passed the accuracy rule, including τ = τ_c, so the smallest ratio, τ/τ_c = 1, was locked; D1 was locked at 12 bits and E at tolerance 10⁻². The sensor score was slightly worse with the cell sampler than with an ideal sampler (confirmation Δ/G 0.070 against 0.051) but stayed inside the rule. All locked settings passed confirmation, and in the counting step the re-run H1 PF reproduced the stored H1 loss sums exactly on all 24 seeds, as required by the registered stop rule.

Across the 24,085 observations of the counting seeds, the modelled energies were as follows.

| | Energy, median (5–95%) |
|---|---|
| Hybrid H | 5.1 mJ (1.4–20) |
| Cheapest digital (per draw) | 0.24 mJ (0.09–0.60) |
| D1 on ASIC / D2 on ASIC | 0.28 / 0.26 mJ |
| E on ASIC | 5.6 J |

This gives **R_E = 22.1 (4.8–116)**. The cheapest comparator was an ASIC implementation of a digital PF in every draw (D1 in 53%, D2 in 47%). The exact filter was never the cheapest, because it must update all 2¹⁶ states; in P4a it had been the cheapest.

Five secondary analyses, each specified in the registration as able only to lower the verdict, did not change the band: a 1:2 clock asymmetry (22.1), measured bias currents of 14–20 µA (67), the hybrid with twice the particles against the N = 128 denominator (43), a float64 digital step (23.7) and one packed random word per D1 attempt (22.6). Two cases were reported descriptively and not used for the verdict: a device from a 2017 measurement with a correlation time of about 0.6 ms (about 13,500) and a 1 ns device at the same cell powers (0.97, 0.65–1.39).

**Where the energy goes.** The median shares of propagation and settle add to about 89%. Both are cell static power × running time, proportional to τ_c. In the cost model, the digital PF makes about 4,100 kernel attempts per observation at a few pJ each. The hybrid has about 8,200 cell clock events per observation, and its cells draw static power while the network runs.

Even with the cell static power set to zero, the hybrid's remaining terms would exceed the cheapest digital filter in 94.6% of draws.

Full result, including the run notes (two restarts of the selection job, both on code identical to the registered commit): `plans/phys/RESULT_P4b_1231.md`.

## 6. Post-hoc map: what device would be needed (not registered)

After the verdict, we used the frozen cost model, counts and draws to fix τ_c on a grid from 0.1 ns to 10 µs, and multiplied the cell static terms by a factor k from 10⁻³ to 1 (`code/phys/p4b_map_posthoc.py`, Figure 1). The scaled terms are the sampler and clock bias, the two comparators, the input circuit, and hold and gating leakage. Chip-level static power stays at its drawn value, and write-back current and energy are held fixed (the pin current is kept at its drawn value by compensating its coefficient). A first version that also scaled the pin current gave the same lowest median (0.94). The map is descriptive and does not change the registered result.

![Figure 1. Median R_E over device correlation time and cell static power (post hoc). Thick line: R_E = 1. Shaded band: the frozen τ_c range. Star: the primary median.](../../figures/phys/p4b_map_posthoc.png)

At the drawn cell powers (k = 1), the median R_E falls below 1 only at the grid points with τ_c of about 2 ns or less. With k = 10⁻³ it falls below 1 at the grid points with τ_c below about 35 ns. The lowest median on the explored grid is about 0.94, at the smallest tested τ_c and k, and even there only about 64% of draws have R_E < 1. This is a grid result, not a lower bound outside the explored range.

At that corner, about 71% of the hybrid's remaining energy is the gather network, which moves resampled parent states into the child cells. Our frozen model charges the digital PF the same gather (an all-nodes multiplexer tree); in the primary it is about two thirds of the cheapest digital filter's energy. What the physical sampler can save is the propagation, and on a 7 nm ASIC the propagation is already cheap.

The shared gather charge favours the hybrid. A conventional digital PF could copy resampled states by indexed register or SRAM reads at much lower cost. Reducing the digital-side gather would raise R_E and could remove the near-parity region, so that region is a property of this cost model, not a bound for every implementation.

## 7. What this shows and what it does not

**Shown, under the stated model:**

- On this world, at this accuracy, a hybrid PF with thermal sMTJ cells in the frozen parameter ranges costs more energy than a digital PF on a modelled 7 nm ASIC, by a median factor of about 22.
- The main reason is that a cell draws static power for as long as it runs, so its energy per update scales with static power × τ_c. With microsecond devices this is larger than a digital update.
- Because the hybrid keeps the same resampling data movement as the digital PF, its best case on the explored grid, under this cost model (which charges both sides the same gather), is near parity.

**Not shown:**

- Anything about measured hardware. No device or circuit was built.
- Anything about p-bits in general. Fixed-distribution sampling, optimisation, and larger worlds where a digital propagation step is expensive are different questions.
- That faster devices would give an advantage. The 1 ns case reaches only parity (its 5–95% range, 0.65–1.39, straddles 1), and that combination of speed and power has not been demonstrated.
- An effect of the hybrid design itself. P4a and P4b differ in more than the design.

**Limitations.**

- One small world (16 sites), one temperature and one observation setting.
- Device assumptions: equal clock dwell rates, a rate-tilted sampler with constant total rate, an exact sigmoid, pinning by a current step, ideal device spread and couplings.
- Device-group parameters were drawn independently. This departure from the plan is declared; a joint sensitivity gave medians of 18.6 and 19.8.
- The comparators are modelled, not implemented chips.

**Implication for the design question in §1.** A physical sampler can only save energy where propagation, not data movement or the digital step, dominates the digital cost. Where it does, the device must be fast: correlation times in the nanosecond range at the assumed cell powers, which are themselves optimistic next to measured junctions (14–20 µA bias). A next study should first find a task where that holds against a strong digital sampler, and preregister it.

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

- H′ is almost never cheaper than C for τ ≥ 8 ns (about 1% of draws at k = 8 and 8 ns; none at k = 4).
- H″ is cheaper than C in most draws when τ is short: at k = 8 the median ratio crosses 1 near τ ≈ 250 ns (k = 4: ≈ 40 ns). At 65 ns, H″ loses at k = 4 (median ratio 1.13). The points at 8 ns and 65 ns combine the speed of one reported device (Hayakawa et al. 2021; the 130 ns sampling time of Iftakher et al. 2026) with the tilt power of another (Jia et al. 2024). They are not measurements of a single device, so the pre-set rule for continuing ("a reported device below the line") is not strictly met.
- Assumptions. H″ is tilted directly by the analog crossbar output, so it needs no DAC; C needs its DAC only to make the random threshold. If the weighted sum were digital, H″ would also need a DAC, but the comparison against the all-digital update is an upper bound, so that conclusion is unchanged. We assume the tilt can reach the needed resolution and linearity, and neither H″ nor C includes the transimpedance amplifier or other crossbar periphery.
- The result depends strongly on the assumed driver power and on the DAC type. With a C-2C DAC, C at k = 8 drops to about 33 fJ.
- **Upper bounds (no crossbar periphery).** In an all-digital update the random part (k = 8 plus one compare) is a median of 1.5% of the energy for 16 couplings (95th percentile 5%), 0.09% for 256 and 0.006% for 4096. Against C with a crossbar, the upper bound on the saving from H″ at 8 ns is 25%, 4% and 0.3% for 16, 256 and 4096 couplings at the primary k = 4 (67%, 24% and 2% at k = 8). The saving per sample does not depend on the number of couplings, so its share falls as the weighted sum grows.

In one sentence: using the free thermal fluctuation with a voltage tilt and an instantaneous read can make the probability-generating step cheaper than a random-number generator and comparator, if the device is fast (tens of nanoseconds or less) and the driver is small: about five times at k = 8 and 8 ns (about two times against a C-2C DAC), less than two times at k = 4, and a loss at k = 4 and 65 ns; but against an all-digital update that step is a few percent of the energy or less, and against an analog crossbar its share shrinks as networks become more densely connected. Results: `plans/phys/p5/RESULT_P5s0_1231.md`, `results/phys/p5s0_breakeven.json`. The plan and the results were reviewed by a separate Claude instance, ChatGPT, Gemini and Grok; their corrections changed wording only, not the computation.

## 7b. Follow-up: sparse p-bit updates and learning (stage 0′, not registered)

P5 stage 0 left one place where the probability-generating step could matter: networks in which each p-bit has few couplings, so that the weighted sum is cheap. We also asked whether learning (Boltzmann-machine updates of the couplings) changes the picture. For learning the answer follows from one inequality: every sample still needs the local field, and gradient and write costs are paid by every design, so against a design that forms the field in the same way the saving cannot exceed the inference value.

We compared, per update of one p-bit with d couplings and k-bit probability resolution (states ±1, so the field is a sign-selected sum with no multiplication):

- D, an all-digital p-bit: weights in registers or SRAM, k + ⌈log2 d⌉-bit adds, a piecewise-linear or noise-and-sign threshold (a lookup table as sensitivity), a shared LFSR word (k/32 of a word per sample, which favours D), one compare, and d bits of wiring for the neighbour states;
- H″a, an sMTJ p-bit: the d weights summed as currents in a small resistive array, converted to a voltage and held, the device tilted by that voltage for 2τ and read once by a sense amplifier; the same wiring; parasitic capacitance of the lines and summing node;
- C-a, the same analog sum, conversion and wiring as H″a, but a shared random word, a capacitive DAC and a comparator instead of the sMTJ. The ratio C-a/H″a is the part of any gain that comes from the p-bit itself rather than from summing in analog.

Plan, number table and code were frozen before one run (commit 143a4bf9e; `plans/phys/p6/PLAN_P6s0_v1_1.md`, `results/phys/p6s0_ranges.json`, `code/phys/p6_sparse.py`). New numbers are the energy of an add (the 45 nm value of Horowitz 2014 as quoted by Han et al. 2016, Table I, as the upper end) and of a register access (set to the same per-bit range, since Sze et al. 2017, Fig. 22, put a register-file access at about the cost of one ALU operation), the lookup-table energy (Singh et al. 2024), the static power of the current-to-voltage stage, resistive write energy (0.1–7 pJ) and a few design rules, all with sources or labelled as assumptions. Before the run, a reviewer computed indicative values with an earlier version of the formulas; the decision rule was then made stricter (a second condition against C-a, both d = 4 and d = 8, learning as well), and a few cost changes that favour the p-bit were disclosed. The result is therefore not an independent prediction.

Pre-set rule: for d = 4 and d = 8 at k = 8 and τ = 8 ns, the median of E_D/E_H″a must be at least 2 for every D variant with register or SRAM weights, and the median of E_C-a/E_H″a must be at least 2; learning (correlation counting d/2 adds per sample, writes every M = 10 updates) must meet the same rule.

As a check run before any ratio, D with register weights and a piecewise-linear threshold costs 0.21 pJ (d = 4) and 0.39 pJ (d = 8) per update, the same order as the 0.29–1.07 pJ reported for a 7 nm p-bit ASIC (Aadit et al. 2026).

Medians of energy-per-update ratios (k = 8, τ = 8 ns; 10,000 draws):

| d | D(register)/H″a | D(SRAM)/H″a | C-a/H″a |
|---|---|---|---|
| 4 | 1.35–1.45 | 4.05–4.24 | 1.44 |
| 8 | 1.43–1.50 | 4.47–4.60 | 1.25 |

- Neither condition is met, so by the pre-set rule we did not pursue this design further. In the sensitivity case with a lookup-table threshold in D (register weights), D/H″a is 2.07 at d = 4 and 1.85 at d = 8; this variant was not part of the decision rule.
- The fourfold gain over SRAM-weight digital comes mostly from where the weights are kept. With weights in registers next to the adder, the gap is 1.3–1.5 times. At d = 4, C-a and register D cost about the same, so the remaining difference (1.45 times) is largely attributable to the sMTJ; at d = 8 about half of it comes from the analog sum.
- The p-bit's own gain (C-a/H″a) is largest at d = 2 (1.74 at k = 8) and approaches 1 as d grows (1.13 at d = 16). At k = 4 it is 1.02–1.13 at 8 ns and 0.97–0.99 at 65 ns. The saving in the probability-generating step found in §7a becomes 0.97–1.74 times for the whole update once the local field and wiring are included.
- Without the hold capacitor (the summed current kept flowing for 2τ), C-a/H″a is 0.24–1.31, above 1 in only 3 of 16 settings.
- In learning (M = 10), H″a uses more energy than register D (ratio 0.83–0.89) and saves 10–20% against C-a. No write interval up to 10^4 brings every ratio to 2, because even in inference C-a/H″a never exceeds 1.74.
- The share of draws above a factor of 2 (26% against register D, 21% against C-a at d = 4) describes the assumed log-uniform ranges, not a probability for real hardware.
- Limits: no circuit was built; the accuracy of the analog sum and of the tilt is assumed; correlation between successive samples, speed and area are not evaluated. To match one 1 GHz digital p-bit, 16–130 sMTJ p-bits are needed (τ = 8–65 ns), and their resistors and conversion stages are not included in the area proxy. Excluding leakage favours H″a; adding it changed the ratios very little.

Results: `plans/phys/p6/RESULT_P6s0_0101.md`, `results/phys/p6s0_result.json`.

## 7c. What the stages together show

In the modelled estimates for the specific tasks and designs of this study, and against the primary comparators, we did not find an energy gain of at least a factor of two from the physical stochastic MTJ. The evidence differs in strength: P4b was preregistered, while §7a and §7b were frozen by commit only and §7b was set up after seeing indicative values. The reasons differ by stage:

1. In the hybrid particle filter (P4b), the sMTJ cells draw bias current for the whole time they run; cell static power multiplied by run time is about 89% of the hybrid's energy.
2. A voltage tilt and an instantaneous read remove that cost and can make the probability-generating step cheaper (about five times at k = 8 and 8 ns, about two times against a C-2C DAC, less than two times at k = 4; §7a), but this step is a small part of an update.
3. With few couplings that step becomes a larger part, but against an all-digital p-bit with weights in registers the whole-update gain is 1.3–1.5 times, and against the same analog sum with an ordinary random-number generator 1.25–1.44 times (§7b).
4. In learning, write and correlation costs are paid by every design; with weights written every 10 updates, the sMTJ design uses more energy than the register-weight digital p-bit (ratio 0.83–0.89).

These statements hold for the problems, designs and literature ranges used here. They do not show that stochastic MTJs can never save energy, for example with faster devices, much cheaper sensing, or tasks we did not model.

## 7d. Follow-up: an unannounced switch in the world's speed (P2 stage 0, not registered)

With the energy line closed, we asked a question that does not depend on energy: could a filter that adapts its assumed transition rate track the H1 field better than one using a fixed rate? Before testing any adaptive rule, stage 0 measured how much there is to gain. The Glauber rate switches, without announcement, between k_slow = 1/√c and k_fast = √c (c ∈ {4, 16, 64}, switching rate λ_sw ∈ {1/50, 1/200}; all else as in H1). Three exact filters on all 2¹⁶ states were compared on development seeds 1–6: one told the true rate path, a Bayesian filter over the two rates and the switch, and a filter with one fixed rate, chosen separately on each score on the same seeds (which favours the fixed filter). The attainable gain G = L_fixed − L_Bayes had to be at least max(0.15, 3 × E_PF) of the prior-to-Bayes gap and at least 0.01 nats on both scores, where E_PF is the particle filter's own error; in addition, a rough catch-up estimate for a gradient rule, 3(log c)²/I with I the Fisher information, had to be within the mean number of observations per interval. Plan, code and number table were frozen by commit before one run (71b295387; `plans/phys/p2/PLAN_P2_v1_1.md`, `code/phys/p2_stage0.py`, `results/phys/p2_ranges.json`).

- None of the six settings passed, so by the pre-set rule the adaptive method was not built or tested, and we did not move to another switching world.
- On the hidden sites the gain was at most 0.016 of the prior-to-Bayes gap (0.007 nats). The catch-up condition held only for c = 4, λ_sw = 1/200. On the sensors it reached 0.15–0.17 at c = 64, but the particle filter's own error on the sensors there was 0.11–0.12, so the bar was 0.32–0.35.
- Even the filter told the true rate path gained little over the fixed rate (0.02–0.23 of the gap on the sensors, 0.005–0.02 on the hidden sites). The limit is that knowing the rate is worth little in this world, not that the switch cannot be detected. A plausible reason, not tested, is that the hidden-site posterior is set mostly by the current sensor reading and the spatial coupling at β_c.
- Limits: six development seeds of 2,000 time units each; one world size and observation setting. This does not evaluate any adaptive rule, larger or more densely observed worlds, or other switching variables such as temperature.

Results: `plans/phys/p2/RESULT_P2s0_0101.md`, `results/phys/p2_stage0_summary.json`.

## 8. Reproducibility

Everything is in github.com/mst-design2020/pbit-local-world-model:

- plans and review logs: `plans/phys/`;
- code: `code/phys/h1*.py`, `code/phys/p4a_*.py`, `code/phys/p4b_*.py`, `code/phys/p5_breakeven.py`, `code/phys/p6_sparse.py`, `code/phys/p2_stage0.py`;
- outputs: `results/phys/`;
- logs: `logs/`.

The P4b frozen code is commit 89292bcc2. A Colab notebook (`colab/phys_colab.ipynb`) reruns the P4b counting step on all 24 counting seeds, the energy estimate and the post-hoc map in about ten minutes and checks the outputs against the saved files. Raw outputs were committed before each lock. Each analysis step prints the hash of its inputs.

## 9. How this work was done

The plans, code and text were written with Claude (Anthropic), a large language model, and reviewed at each stage by a separate Claude instance, ChatGPT and Gemini, and from 30 December also by Grok when its free limit allowed (it gave no answer on some rounds, including the stage 0′ plan revision and result). Commits carry a co-author line. The author chose the questions, approved each plan before any computation, and submitted the H1 and P4b registrations on OSF.

## References

- Aadit, N. A. et al. (2026). A programmable probabilistic computer with 1,000,000 p-bits. arXiv:2606.25313.
- Adeyeye, T. N. et al. (2025). Sampling from exponential distributions in the time domain with superparamagnetic tunnel junctions. arXiv:2412.10317.
- Boyen, X. and Koller, D. (1998). Tractable inference for complex stochastic processes. UAI.
- Bolić, M., Djurić, P. M. and Hong, S. (2005). Resampling algorithms and architectures for distributed particle filters. IEEE Trans. Signal Process. 53, 2442.
- Borders, W. A. et al. (2019). Integer factorization using stochastic magnetic tunnel junctions. Nature 573, 390.
- Camsari, K. Y., Faria, R., Sutton, B. M. and Datta, S. (2017). Stochastic p-bits for invertible logic. Phys. Rev. X 7, 031014.
- Camsari, K. Y., Sutton, B. M. and Datta, S. (2019). p-bits for probabilistic spin logic. Appl. Phys. Rev. 6, 011305.
- Doucet, A., de Freitas, N. and Gordon, N. (eds.) (2001). Sequential Monte Carlo Methods in Practice. Springer.
- Glauber, R. J. (1963). Time-dependent statistics of the Ising model. J. Math. Phys. 4, 294.
- Horowitz, M. (2014). Computing's energy problem (and what we can do about it). ISSCC. (Numbers used via Han et al. 2016, Table I.)
- Han, S. et al. (2016). EIE: efficient inference engine on compressed deep neural network. ISCA. arXiv:1602.01528.
- Gordon, N. J., Salmond, D. J. and Smith, A. F. M. (1993). Novel approach to nonlinear/non-Gaussian Bayesian state estimation. IEE Proc. F 140, 107.
- Sidi El Valli, A. et al. (2025). Tunable random telegraph noise in stable perpendicular magnetic tunnel junctions for unconventional computing. arXiv:2509.13458.
- Sze, V., Chen, Y.-H., Yang, T.-J. and Emer, J. (2017). Efficient processing of deep neural networks: a tutorial and survey. arXiv:1703.09039.
- Singh, N. S. et al. (2024). CMOS + stochastic nanomagnets: heterogeneous computers for probabilistic inference and learning. arXiv:2304.05949.
- Daniels, M. W. et al. (2020). Phys. Rev. Applied 13, 034016. arXiv:1911.11204.
- Hayakawa, K. et al. (2021). Phys. Rev. Lett. 126, 117202.
- Iftakher, M. et al. (2026). Intrinsic annealing in a hybrid memristor-magnetic tunnel junction Ising machine. Nat. Commun. arXiv:2506.14676.
- Jia et al. (2024). arXiv:2412.06256.
- Vodenicarevic, D. et al. (2018). arXiv:1806.09124.
- OSF registrations: H1 osf.io/87w5x; P4b osf.io/3ymfd.
