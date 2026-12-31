# PLAN P4b v2 — Energy of the hybrid particle filter on the H1 world

Status: v2, 2026-12-31 (JST). Revised after the separate Claude's review of v1 (13 required changes; log in
plans/phys/reviews/P4b_review_log.md). Not frozen. No counting has been run.
Prior work: plans/phys/先行研究_P4b_ハイブリッド粒子フィルタ_1231.md. Predecessors: P4a (RESULT_P4a_1231.md, "change the
world, not P2"), H1 (osf.io/87w5x, RESULT_H1_1231.md, reading (a)).

## 1. Question (one)
On the H1 primary world (L = 4 periodic Ising field, Glauber dynamics at beta_c, m_obs = 4, q = 0.05, r_obs = 0.5;
evaluation seeds 101-124), what is the energy per observation of the hybrid filter H (stochastic-MTJ p-bit cells run
the particles' Glauber dynamics between observations; a digital unit weights, resamples and writes the states back)
relative to the cheapest conventional filter that meets the H1 accuracy rule (median Delta/G at most 0.1 on both the
sensor and the hidden-site score)? Only the platform varies; the algorithm (bootstrap PF), N and the world are fixed
by H1. N = 128 (smallest passing N in H1); N = 256 secondary.

## 2. Cell design and the mapping assumption
Design (fixed): a latched, Poisson-clocked heat-bath p-bit cell. Each cell has
- a clock source that fires at the times of a Poisson process of rate 1/tau (primary: the exponential dwell times of a
  second superparamagnetic MTJ, as in the temporal sampling of arXiv:2412.10317; its parts are costed);
- a sampler: an sMTJ whose output is compared with the input bias beta h_i (h_i = sum of the 4 neighbour cells' latched
  outputs, formed by an input/coupling circuit per cell);
- a latch that takes the sampler's value only at the cell's clock events and holds it otherwise.
With the sampler's correlation time tau_c much shorter than tau (fixed: tau = 10 tau_c primary; tau = 3 tau_c secondary,
which can only lower the verdict), each clock event draws a fresh heat-bath value, P(s_i = +1) = sigmoid(2 beta h_i), so
the cell flips at rate (1/tau) / (1 + exp(beta dE_i)): the H1 Glauber rate with k0 = 1/tau. Under ideal parts (exact
sigmoid, no spread of tau or bias, independent clocks and samplers, exact couplings), the network of 2,048 cells
(N = 128 particles x 16 sites) implements the H1 proposal kernel exactly, and H has the H1 PF accuracy at the same N.
This is an assumption of the plan, not a tested result. A free-running sMTJ p-bit (no latch, output reacting at once to
neighbour changes) does not implement this kernel; it is out of scope here and would need its own accuracy run.
Check (from the P4a calibration failure): the needed probabilities sigmoid(2 beta_c h), |h| at most 4, lie in
[0.028, 0.972], inside the bias-circuit range found in P4a.

## 3. Comparators (selection rule fixed now)
Eligible conventional set, each costed on a CPU, a fixed-point FPGA design and a projected fixed-point digital ASIC at
7 nm (the node of the projected sMTJ chip):
- (D1) digital bootstrap PF, N = 128, with the H1 random-site clock, at the minimum precision that reproduces the
  kernel to the tolerance assumed for H's ideal sigmoid: one Poisson draw per particle per gap, then per attempt a 4-bit
  site index, a 5-entry table of acceptance thresholds (dE takes 5 values), a 12-bit uniform and a compare;
- (D2) the same PF realised as digital p-bit updates on an ASIC, costed per attempt with the existing range
  digital_ASIC_E_per_pbit_update_7nm (P4a ranges);
- (E) the exact filter by uniformization on the 2^16 states (H1 code; counted as below; labelled an upper bound
  because its truncation tolerance 1e-13 is stricter than the accuracy rule needs; a variant with tolerance set by
  the 0.1 rule is reported).
Mean-field and block filters failed H1 and are not eligible. The denominator is the lowest-energy member of the set.

## 4. Counts (frozen H1 code on seeds 101-124, counters added; stored H1 outputs must be reproduced exactly)
Per observation k and seed:
- gap_k;
- D1/D2: attempts per particle (Poisson(16 x gap_k), as the H1 code draws them), summed; random bits per attempt
  (4 + 12) and per particle per gap (the Poisson draw); likelihood 128 x 4 channel factors; normalisation; systematic
  resampling; state copies for resampled slots (16 bits each); hidden-marginal estimate (128 x 12 accumulations);
- H: cell clock events = attempts (same count in distribution: 2,048 x gap_k expected); powered time 2,048 x gap_k x
  tau; snapshot of 2,048 bits at the observation; write-back (rule in section 5); the same digital weights,
  resampling and marginal estimate as D1;
- E: uniformization terms K_k per gap (H1 code), each a sparse product on 65,536 states with 17 nonzeros per row
  (values and indices read, unless rates are recomputed on the fly; the cheaper of the two is charged), the
  accumulation out = out + w v, and vector traffic (65,536 x 8 bytes read and written per term); likelihood,
  normalisation and the hidden marginals over 65,536 states.

## 5. Energy model (fixed before counting)
H per observation:
  E_H = 2,048 x P_cell x gap_k x tau  +  E_snapshot  +  E_writeback  +  E_digital  +  E_fixed
- P_cell = sampler bias power + clock-source bias power + comparator static + input/coupling circuit static + latch
  leakage (all static, powered during the gap).
- Between the observation and the end of the write-back the cells are halted: clocks gated and latches holding. The
  digital step runs while the world's next gap begins; the filter output for observation k is delayed by that latency.
  This is an offline-energy comparison (section 6); the halt adds a gating circuit per cell (costed) and no
  propagation error.
- E_snapshot: a simultaneous latch of all 2,048 bits and their readout (E_read per bit, readout dead fraction from P4a).
- E_writeback (primary, conservative): all 16 cells of every slot whose parent differs from itself are written (pin and
  release), with the new p4b entries E_cell_write and settling; writes run in parallel across the 128 networks (each
  network has its own write port; one settling time per observation), plus routing of an arbitrary 128-slot
  permutation of 16-bit states (interconnect_E_per_bit x bits x a routing factor). Secondary: Hamming-count writes
  (valid because cells are latched).
- E_digital: weights, normalisation, resampling, marginal estimate, at the D1 ASIC per-op energies; E_fixed:
  controller, clock, leakage and peripheral static share by the P4a chip_overhead rule.
D1, D2, E: op counts x per-op energies (ASIC 7 nm), random bits x digital_RNG_E_per_bit_7nm, memory accesses by the P4a
memory range; CPU: op counts x system energy per op; FPGA: whole-device power x wall time.
ASIC architecture and static rule (fixed now, both sides): clock 1 GHz; the digital filter runs one attempt per cycle
per engine with as many engines as minimise energy (static share charged over the wall time actually used); static
power by the P4a chip_overhead rule, the same rule as H's E_fixed.
Ranges: from results/phys/p4a_ranges.json (frozen, reviewed) where an entry exists. New entries go into
results/phys/p4b_ranges.json with page citations and labels (measured / projected / assumed): clock-source bias power
and dwell-time range; per-cell latch and gating; input/coupling circuit per cell; E_cell_write and settling for pinning
a p-bit state (not the P4a pair-unit E_bias_write); routing factor; memory energy for a 512 KB vector if not covered.
Reviewed and frozen before any count.
Combining: log-uniform draws, 10,000 draws, device-group numbers drawn jointly (P4a section 6).

## 6. Time (reported, not a gate)
Both sides are compared offline: each processes the recorded observation stream, H at the speed its devices set
(propagation chip time gap_k x tau) and the digital side at its fixed clock. Reported per range draw, with medians and
the 90th percentile over observations: H's critical path outside propagation (snapshot, digital step, write-back,
settling) relative to gap_k x tau; the digital side's wall time per observation; and for both, the largest
observation rate (in observations per second) each could follow in real time. These do not decide this plan; a
real-time question would be a separate plan.

## 7. Outcomes
Primary: R_E = (total energy of H over all observations and seeds) / (total energy of the cheapest eligible filter over
the same observations), computed within each range draw; median and 5-95% over draws.
Secondary: tau = 3 tau_c; Hamming-count write-back; N = 256; FPGA p-bit side (test bed); cost shares; break-even P_cell
at R_E = 1; the time numbers of section 6.
Descriptive only: per-site scaling of each cost with L^2 at fixed N (exact grows as 2^(L^2); D1, D2, H roughly
linearly, though the N needed may grow).

## 8. Reading rules (fixed now)
- R_E median above 10: no energy case for H on this world.
- 1 to 10: not favourable on this world; next = a larger world where the exact filter is out of reach and the digital
  PF's attempt count grows, guided by the scaling result. Recorded now as the decision.
- Below 1: a model-based energy advantage of H over the tested comparators on this world under the section 2
  assumptions; P2 may start on this world. Claim limited as in section 9.
- Secondary results can only lower the verdict (P4a convention).

## 9. What this does not claim
No measured hardware. Ideal latched cells (section 2). Any R_E below 1 is relative to the eligible comparators only;
larger-block Boyen-Koller, loopy belief propagation and expectation propagation were not tested in H1, and the 2x2
block filter missed the rule narrowly (sensor 0.121). Device spread, coupling errors and correlated noise are not
modelled; they would change accuracy.

## 10. Stop rules
- Counts fail to reproduce the stored H1 outputs: stop and fix the counter.
- A needed range has no source: label it assumed with a reason, or drop the item with an explicit zero and a reason;
  never fit a range to a desired result.
- After the ranges are frozen, no range changes; later changes are labelled departures.
