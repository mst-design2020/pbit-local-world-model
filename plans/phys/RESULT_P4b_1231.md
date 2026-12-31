# P4b result: modelled energy of a hybrid particle filter with sMTJ cells on the H1 world

Registration: https://osf.io/3ymfd (registered 2026-12-31 14:13 JST). Plan v4.6, ranges v1.0, code frozen at 89292bcc2. Each registered stage was executed once, in order: select (raw outputs) -> lock -> confirm -> count -> energy; the selection job needed two resumes (see Run notes). As the registration disclosed, data generation for the selection and confirmation sets began before registration; no partial output was inspected, and every analysis step ran after registration.

## Answer to the registered question

**R_E median 22.1 (5-95% over range draws: 4.8 to 116).** Reading fixed in advance: above 10 = no energy case for H on this world. No can-only-lower secondary changed the band (the band was already the least favourable one).

This is a model-based estimate, with no measured hardware. It holds under the plan section 2 device assumptions and the frozen ranges.

## Selection and confirmation (accuracy gate: median Delta/G at most 0.1 on both scores)

Selection seeds 204-224 and 249-251 (24 seeds). Lock: `results/phys/p4b_lock_N128.json`, sha256 of the selection rows 0773f14f...

| Filter | Sensor median | Hidden median | Pass |
|---|---|---|---|
| Ideal control (Poisson clocks, fresh heat-bath draws) | 0.053 | 0.073 | yes |
| H, tau/tau_c = 1 | 0.066 | 0.074 | yes |
| H, tau/tau_c = 3 / 10 / 30 / 100 | 0.061 / 0.054 / 0.052 / 0.053 | 0.077 / 0.073 / 0.077 / 0.075 | yes (all) |
| D1, 12-bit / 16-bit / float32 | 0.054 / 0.054 / 0.055 | 0.073 / 0.074 / 0.073 | yes (all) |
| E, 32-bit fixed point, tol 1e-2 | 5e-6 | 7e-6 | yes |

Locked: r* = 1 (every grid ratio passes, so the smallest is chosen), D1 rung 12-bit, E tolerance 1e-2 (32-bit). Confirmation on 225-248 (`p4b_confirm_N128.json`): ideal control passes, H eligible, D1 eligible, E variant 32bit_0.01, no N = 256 fallback. The 1:2 clock-asymmetry secondary at r* passes on both sets (reported only).

## Counts on seeds 101-124 (24,085 observations)

The count step re-ran the H1 PF at N = 128 and matched the stored H1 sums on 24 of 24 seeds (stop rule passed).

| | Total over all observations | Per observation (mean) |
|---|---|---|
| H clock events | 1.96e8 | about 8,200 |
| H latch changes | 1.30e7 | about 540 |
| H sampler transitions | 4.09e7 | about 1,700 |
| D1 attempts | 9.82e7 | about 4,100 |
| E uniformization terms | 1.04e6 | about 43 (per state vector of 2^16) |

## Energy (median, 5-95% over 10,000 draws)

| Side | Energy over seeds 101-124 |
|---|---|
| H (sMTJ cells + digital weights/resampling) | 5.1 mJ (1.4 to 20) |
| Cheapest eligible comparator (per-draw minimum) | 0.24 mJ (0.09 to 0.60) |
| D1 ASIC / D2 ASIC | 0.28 mJ / 0.26 mJ |
| D1 FPGA / D1 CPU | 99 mJ / 162 mJ |
| E ASIC / CPU / FPGA | 5.6 J / 1.4 kJ / 3.2 kJ |

The cheapest comparator was D1 on an ASIC in 52.9% of draws and D2 on an ASIC in 47.1%. E was never the cheapest: on this world the exact filter has 2^16 states, so the PF is the cheap digital method (unlike P4a).

Where H's energy goes (median shares): propagation 51%, settle 38%, fixed costs 3%, gather 3%, write-back 1%, digital step 0.2%. The median shares of propagation and settle add to about 89%. Both are cell static power (sampler and clock bias, two comparators, input circuit, hold leakage) x powered chip time, which is proportional to tau_c.

Break-even (all other H terms kept, solve for the powered-cell power P_on that gives R_E = 1). P_on is the power of one powered cell: sampler and clock bias, two comparators, the input circuit, and hold leakage; it multiplies the propagation and settle time. The residual keeps the chip static power x wall time, the halt term, gating, events, snapshot, write-back, gather and the digital step. in 94.6% of draws no P_on reaches R_E = 1, because H's other terms (fixed costs, gather, write-back, events, digital step; about 11% of H) already exceed the cheapest comparator's whole energy. In the other 5.4% of draws the break-even P_on has median 1.3e-7 W per cell. For scale, the drawn P_on over all draws has median 1.5e-5 W (5-95%: 4.9e-6 to 3.3e-5 W); the two medians come from different sets of draws.

## Secondaries that can only lower the verdict (medians)

| Secondary | R_E median (5-95%) |
|---|---|
| Clock dwell asymmetry 1:2 | 22.1 (4.8 to 116) |
| Measured bias current 14-20 uA | 67 (16 to 306) |
| H at N = 256 against the N = 128 denominator | 43 (10 to 229) |
| H's digital step at float64 op energies | 23.7 (5.7 to 118) |
| D1 with one packed uniform per attempt | 22.6 (4.8 to 122) |

## Reported only (not used for the verdict)

| Case | R_E median (5-95%) |
|---|---|
| 2017 measured device (tau_c only changed) | 13,500 (3,500 to 48,000) |
| tau_c = 1 ns (speculative device) | 0.97 (0.65 to 1.39) |
| Hamming-count write-back | 21.8 |
| FPGA p-bit test bed as H | 53 |
| Comparators with ASIC-filter chip overhead | 31 |
| Joint device draws, same / opposite direction | 18.6 / 19.8 |
| D2 ASIC energy under the plan's literal reading (5 kernel ops per attempt added) | 0.31 mJ (0.13 to 0.75), against 0.26 mJ in the primary (an energy, not an R_E) |

Time per observation (plan section 6; offline processing of the recorded stream): halt time T_halt median 58 ns, which is 0.022 of the propagation time at the median observation and 0.14 at the 90th-percentile observation (per-draw medians); H about 6.6 us (mean), D1 ASIC about 82 ns (median), E ASIC about 0.3 ms. Largest observation rate processed: H about 1.5e5 per s, D1 ASIC about 1.1e7 per s, E ASIC about 2.6e3 per s.

## Reading

1. Accuracy is not the problem on this world at N = 128. The cell network reaches the H1 accuracy rule at every ratio tried, including tau = tau_c. The latch lag costs a little on the sensor score (selection: 0.066 vs 0.053 for the ideal control; confirmation at the locked ratio: 0.070 vs 0.051) but stays inside the gate.
2. Energy is. Under the comparator's 7 nm ASIC energy model (a modelled comparator, not an operating chip), D1 needs about 4,100 random-site attempts per observation at a few pJ per attempt. The cell network makes about twice as many clock events (about 8,200 per observation at r* = 1), and its cells draw static power (bias, comparators, input circuit) continuously over a chip time of microseconds (tau_c = 0.3 to 3 us in the frozen ranges). The median shares of these terms add to about 89% of H's energy.
3. The result moves most with the device time scale. With the 2017 measured device R_E is about 13,500. Even with a speculative 1 ns device at the same cell powers, H reaches only about parity (R_E 0.97, 0.65 to 1.39; reported only). That joint operating point (1 ns correlation time with these cell powers) has not been demonstrated. Lower cell power alone is not enough in most draws: even at zero cell power, H's other terms, which include the chip static power x wall time (also proportional to tau_c), exceed the cheapest comparator in 94.6% of draws. A faster device lowers both parts.
4. The modelled ratio in P4b (median about 22) is much smaller than in P4a (median about 4.7e4, a different, non-hybrid design on a different world). This is descriptive, not an estimate of the effect of the hybrid design; the two studies differ in world, design and comparator.

Per the registered reading (above 10), there is no energy case for H on this world, and P2 does not start on this world.

## Deviations and run notes

- The selection run stopped once at seed 208 (the machine was stopped at 05:13 UTC while no turn was active) and was resumed at 06:53 UTC from commit 5624850c7 with the same seeds; it stopped again at the 2 h task limit after seed 236 and was resumed, also from 5624850c7. A job is one whole seed and is deterministic in its seeds, so every seed that was running at a stop was recomputed from scratch. `git diff 89292bcc2 5624850c7 -- code/` is empty, so every seed after 208 ran on the frozen code cited in the registration. The registration text said seeds 201-248 would come from commit 489afbc96 and 249-251 from 89292bcc2; seeds 209-248 came from 89292bcc2-identical code instead. The registration's own diff check states the two commits give the same accuracy runs (h1.py identical, p4b_accuracy.py differs only in its seed list, p4b_cells.py only in counter output). Raw outputs were committed before the lock (49300721c, sha256 566bce08...). The output file keeps rows sorted by seed, and the lock hash is taken over the selection-seed rows only, so the order in which seeds finished does not enter the hash.
- Seeds 201-203 were computed by the same run (the code's range is 201-251) and excluded by the lock as registered.
- No other departure from the registered steps.

## Files

`results/phys/p4b_select_N128.json`, `p4b_lock_N128.json`, `p4b_confirm_N128.json`, `p4b_counts_N128.json`, `p4b_energy_N128.json`; logs in `logs/p4b_*.log`.
