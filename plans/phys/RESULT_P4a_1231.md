# RESULT P4a — time and energy of the P1d configuration (2026-12-31 JST), revision 2

Plan: PLAN_P4a_v4_4.md (frozen f9be5c8eb). Ranges: results/phys/p4a_ranges.json (frozen f35d068, v6.6).
Code: code/phys/p4a_count.py, p4a_a2.py, p4a_energy.py. Results: results/phys/p4a_counts.json, p4a_a2.json, p4a_energy.json.

Revision note: the first run (commit 503c5c24f) used the smallest exit rate as Lambda (a code error found by the
separate Claude reviewer before acceptance). The counting and energy scripts were corrected and rerun once; the
A2b sizing (which does not use Lambda) is unchanged. All numbers below are from the corrected run.

## Counts (landscapes 61-84, primary regime, per observation)
- The repeated P1d run reproduces the stored R6m16 loss bit for bit on all 24 landscapes. On every members' free segment the recorded Lambda
  equals the free generator's (checked in code); forward samples use the same free generator by construction
  (not checked per segment).
- Uniformization attempts, mean per observation: members' free run 1.8k, members' pulses 6.6 million,
  forward samples 28.9k. The pulses dominate.
- The pulse attempts are heavy-tailed: the slowest member's pulse needs a median of 198 attempts, 552 at the
  90th percentile, 4.0e4 at the 99th, and up to 1.7e8 (mean 1.1e5). The steep likelihood term makes
  neighbouring pair energies differ by up to the cap ECLIP = 30, so when the observation falls far from a member's
  latch the largest pulse rate approaches e^15 times the base rate (the cap bounds the tail).
- Free run: 28 attempts per chain per gap.
- Calibration check (reported, not a gate): the needed move probabilities q = Q_ij/Lambda span 9.4e-14 to 1.
  With q = (tanh(beta (V_IN - V0)) + 1)/2, the smallest q needs V_IN = -0.73 V (integrated case, V_supply 0.8 V),
  -1.64 V (1.8 V) or -2.8 V (discrete fit of Singh et al.), all below the lower rail. Within the rails q is limited
  to about 2.4e-5 ... 1 - 2.4e-5, and an 8- or 12-bit DAC does not reach below that. The pulse as specified could
  not be set by this bias circuit without another mechanism The primary energy
  therefore assumes the needed probabilities are realised exactly: it is a conditional engineering estimate, not an
  implementable sMTJ design (descriptive; added by ranges v6.6).

## Conventional comparators
- Exact filter (eigenbasis): about 4.6k operations including likelihood adds, normalisation and
  smoothing (a multiply-add counted as 2; the plan estimated 2-3k) + 288 exponentials per observation; both
  are included in the comparator energies, and no A2b cost enters the exact-filter cost.
- Bootstrap particle filter A2b, histogram readout, lambda from landscapes 7-12: median Delta/G 1.60 / 0.84 /
  0.41 / 0.19 / 0.088 / 0.046 / 0.024 / 0.011 for N = 8 ... 1024; smallest qualifying N = 128 (62.5% of
  landscapes at <= 0.1). P1d needed 64 members + 1,024 forward samples for 0.095.
- Cheapest qualifying filter: the exact filter on the projected digital ASIC in 92% of draws, on a CPU in 7%.

## Primary outcome (thermal sMTJ, 10,000 draws, median [5%, 95%])
- Energy per observation: sMTJ p-bit 5.0 mJ [1.2, 22]; cheapest conventional 110 nJ [15, 780].
- R_E = 4.7e4 [4.1e3, 5.8e5]; per-landscape medians 590 to 2.2e5.
- Almost all of the sMTJ energy is static power x time during the members' pulses (static 4.7 of 5.0 mJ).
- Break-even: even with zero device static power the p-bit side exceeds the conventional filter in every draw
  (the chip's peripheral static power over the long pulses alone is larger), so no break-even device power exists.
  The json's negative break-even values (static scale, chain power; negative in 100% of
  draws) mean exactly this: no physical break-even exists. As a ceiling only, if every other p-bit cost were zero,
  the energy per attempt would have to be below 17 fJ [2.3, 118] for 6.6 million attempts per observation.

## Feasibility gate (plan section 8)
- Slowest member's pulse chip time / gap chip time: pooled median over observations and landscapes 11.9; bound 0.1;
  100% of observations fail. With settling the median is the same to three digits (the ratio depends on the device
  only through settling). The instant pulse needs 3 tau_obs of chain time at rates up to e^15 times the base rate,
  while the free run needs about one gap.
- Critical path (sequential: program pulse biases, slowest pulse, restore biases, latch and initialise forward
  samples, free run and forward samples in parallel over the gap, readout). Shortest supported observation
  interval (plan section 8, median): 0.24 ms [0.09, 0.67]. The mean, 0.11 s, is driven by the tail and is what the
  energy uses (json: mean_chip_time_per_obs_s_used_for_energy; the median is shortest_obs_interval_s_median_obs).

## Reading (fixed in advance)
R_E median 4.7e4 > 10 and the gate fails: in this world there is no hardware case for the P1 configuration.
The next step is to change the world (a state space where exact and particle filtering are costly), not P2.

## Secondary results (reported in full; for this plan's verdict they can only make it less favourable to p-bits)
| case | R_E median [5%, 95%] |
|---|---|
| no power gating | 5.0e5 [4.0e4, 6.1e6] |
| pessimistic single-flip moves | 7.6e4 [6.4e3, 9.4e5] |
| XOR4 whitening | 1.8e5 [1.5e4, 2.3e6] |
| 2017 device (604 us) | 3.0e7 [3.6e6, 2.8e8] |
| ASIC overhead architecture-specific | 3.9e5 [3.3e4, 3.9e6] |
| bias current 0.1-1 uA (sensitivity) | 2.0e4 [1.8e3, 2.8e5] |
| 1 ns attempt time (speculative) | 50 [6.1, 470] |
| actuated sMTJ (9.6 ns cycle, 1.6 pJ) | 290 [46, 2.1e3] |
| FPGA p-bits (frozen rule: 59-71 pJ per update) | 7.9e3 [1.1e3, 5.6e4] |
| FPGA p-bits, whole-platform power x wall time (departure) | 4.4e6 [6.1e5, 3.1e7] |
| joint device draws, same direction (sensitivity) | 4.2e4 [2.3e3, 1.1e6] |
| joint device draws, opposite direction (sensitivity) | 4.2e4 [6.2e3, 3.2e5] |

The FPGA whole-platform case is far worse than the per-update rule because it charges the whole platform's
power (150-180 W, scaled linearly from the 50,653-p-bit system) for the full wall time, idle logic included.

What drives the result: the members' correction pulses. Their largest rates span up to e^15 of the base rate, so
a device that must resolve the fastest rate spends millions of attempts per observation while biased. No device case in the ranges, including the speculative 1 ns one (R_E 50), comes close to parity. This does not
show that p-bit computing is inefficient in general: it shows that this 32-state filtering task, with its correction
pulses, is a very unfavourable application for this sMTJ ensemble design.

## Departures and limits
- ASIC filter time = operations at 1 op/cycle, 100 MHz (not in the frozen ranges; it lengthens the ASIC's static
  energy, which favours the p-bit side). A2b CPU random numbers at 1 pJ/bit (not in the ranges). An FPGA p-bit
  whole-platform case (150-180 W, uniform, scaled linearly with p-bit count) is added beside the frozen per-update
  rule. Dead-time fraction drawn uniform on [0, 0.2] (log-uniform impossible with a zero lower bound).
  Forward-sample initialisations charged as interconnect, not bias writes; N latch writes carry no settling (both negligible).
- The plan (section 6) asks that same-device numbers be drawn jointly; the frozen ranges give no correlation, so
  the primary draws are independent (departure). Joint draws with one shared quantile for attempt time, bias current
  and comparator power, in either direction, give medians 4.2e4 (table above); the reading does not change.
- Not computed (no frozen range): duty-cycle and hardware-reuse cases (reuse would lengthen the critical path
  and so raise the peripheral static energy).
- Descriptive scaling with M (no claim): with D fixed, the base rate k0 = D M^2, so attempts per chain per unit
  world time grow as M^2 and devices per chain as M, i.e. the p-bit side grows about as M^3; the exact filter by
  eigenbasis grows as M^2 per step (O(M) for a tridiagonal propagator by other methods). This configuration does
  not become favourable with M in this 1-D world.
- No hardware was measured; energies are literature ranges times counts; the pair unit is assumed to exist.
