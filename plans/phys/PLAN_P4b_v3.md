# PLAN P4b v3 — Energy of the hybrid particle filter on the H1 world

Status: v3, 2026-12-31 (JST). Revised after the separate Claude's reviews of v1 and v2 and Gemini's review of v2 (log in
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

## 2. Cell design, its kernel, and an accuracy check before counting
Units: in H1 each site has its own attempt rate k0 = 1 (the code's random-site clock has total rate 16 k0 and picks a
site uniformly), and a site flips at rate k0 / (1 + exp(beta dE_i)). One world time unit = 1/k0.
Design (fixed): a latched, Poisson-clocked heat-bath p-bit cell. Each cell has
- a clock source that fires at the times of a Poisson process of rate 1/tau (primary: the exponential dwell times of a
  second superparamagnetic MTJ, as in the temporal sampling of arXiv:2412.10317) and a transition detector;
- a sampler: an sMTJ telegraph process with correlation time tau_c whose bias is set by beta h_i, h_i = sum of the 4
  neighbour cells' latched outputs (input/coupling circuit per cell, including the neighbour fan-out wiring);
- a latch that takes the sampler's value only at the cell's clock events and holds it otherwise.
In the ideal limit tau_c / tau -> 0 each clock event draws a fresh heat-bath value and the network is the H1 Glauber
kernel with k0 = 1/tau. At finite tau/tau_c it is not exact: exponential clock gaps make some draws correlated with
the previous value (expected memory tau_c / (tau + tau_c)), and the sampler needs about tau_c to follow a change of its
bias after a neighbour flips. The plan therefore models the cell explicitly (telegraph sampler with bias-dependent
rates whose stationary probability is sigmoid(2 beta h_i), bias following the neighbours' latches, Poisson clock) and,
before any counting, runs an accuracy check: the H1 PF code at N = 128 on seeds 101-124 with only the propagation step
replaced by this cell model, scored by the H1 rule (median Delta/G at most 0.1 on both scores). Grid fixed now:
tau / tau_c in {3, 10, 30, 100}. The smallest passing ratio is the one costed (r*). If none passes, H is not eligible
and the plan stops with that result. "Ideal parts" is kept only for device spread and coupling accuracy.
tau_c is the P4a thermal-sMTJ attempt_time draw (0.3-3 us); tau = r* x tau_c. Device cases: the 2017 measured junction
(much slower; raises H's powered time, can only lower the verdict) and the 1 ns speculative case (favourable to H;
reported, cannot raise the verdict).
Bias range: the needed probabilities sigmoid(2 beta_c h), |h| at most 4, lie in [0.028, 0.972], far from the tail
probabilities (about 1e-13) that the P4a bias circuit could not produce. That the circuit reaches this range with an
exact sigmoid is a device assumption, not verified here.

## 3. Comparators (selection rule fixed now)
Eligible conventional set, each costed on a CPU, a fixed-point FPGA design and a projected fixed-point digital ASIC at
7 nm (the node of the projected sMTJ chip):
- (D1) digital bootstrap PF, N = 128, with the H1 random-site clock in fixed point: one Poisson draw per particle per
  gap (inversion of Poisson(16 gap_k) against a per-observation CDF: one uniform plus about 16 gap_k compares), then
  per attempt a 4-bit site index, a 5-entry table of 12-bit acceptance thresholds (dE takes 5 values), a 12-bit uniform
  and a compare. Eligible only if a fixed-point run at N = 128 on seeds 101-124 passes the H1 rule; otherwise 16 bits;
- (D2) the same kernel as D1 (random-site clock, not sweep-ordered Gibbs, which is a different kernel without an H1
  accuracy result and is excluded), with digital_ASIC_E_per_pbit_update_7nm replacing only "threshold lookup + uniform
  + compare"; the site index, Poisson draw, state memory, weights, resampling and marginals are charged as in D1.
  chip_overhead.fraction_of_dynamic is not applied to the D2 per-update entry (it already includes links at its high
  end; P4a note), but is applied to D2's other digital work as to D1;
- (E) the exact filter by uniformization on the 2^16 states in 32-bit fixed point (H1 code; counted as below). The
  H1 tolerance 1e-13 is stricter than needed, so a loose variant is eligible: tolerance grid 1e-2 to 1e-10 by decades,
  scored against the H1 exact run as reference, choosing the largest tolerance whose median Delta/G is at most 0.1 on
  both scores.
Mean-field and block filters failed H1 and are not eligible. The denominator is chosen within each range draw: the
minimum over {D1, D2, E} x {CPU, FPGA, ASIC} of the total energy over all observations and seeds.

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
  (a stored table would be about 9 MB and not on chip, so rates are recomputed on the fly from the state's 4-neighbour
  sums; the stored-table variant is charged only if cheaper), the
  accumulation out = out + w v, and vector traffic (65,536 x 4 bytes read and written per term, 32-bit); likelihood,
  normalisation and the hidden marginals over 65,536 states.

## 5. Energy model (fixed before counting)
H per observation:
  E_H = 2,048 x P_cell x gap_k x tau  +  E_snapshot  +  E_writeback  +  E_digital  +  E_fixed
- P_cell = sampler bias power + clock-source bias power + comparator static + input/coupling circuit static + latch
  leakage (all static, powered during the gap).
- Between the observation and the end of the write-back the cells are halted: clocks and sampler bias gated, latches
  holding. During the halt the 2,048 cells draw P_cell x power_gated_leakage_fraction; at restart each gap is charged a
  settle of 3 tau_c at full P_cell. The halt adds a gating circuit per cell (costed) and no propagation error.
- E_snapshot: a simultaneous latch of all 2,048 bits, their readout (E_read per bit; latched outputs have no readout
  dead time) and moving them to the digital unit (interconnect_E_per_bit x 2,048).
- E_writeback (primary, conservative): all 16 cells of every slot whose parent differs from itself are written (pin and
  release), with the new p4b entries E_cell_write and settling; writes run in parallel across the 128 networks (each
  network has its own write port; one settling time per observation), plus routing of an arbitrary 128-slot
  permutation of 16-bit states and the broadcast of the resampling indices to the 128 write ports
  (interconnect_E_per_bit x bits x a routing factor). Secondary: Hamming-count writes (valid because cells are latched).
- E_digital: weights, normalisation, resampling, marginal estimate, at the D1 ASIC per-op energies; E_fixed:
  controller, clock, leakage and peripheral static share by the P4a chip_overhead rule.
D1, D2, E: op counts x per-op energies (ASIC 7 nm), random bits x digital_RNG_E_per_bit_7nm, memory accesses by the P4a
memory range; CPU: op counts x system energy per op; FPGA: whole-device power x wall time.
ASIC architecture and static rule (fixed now, both sides): clock 1 GHz; the digital filters run 128 engines (one per
particle), one attempt per cycle per engine (1 engine is a secondary case); static power by the P4a chip_overhead rule
(static_W over the wall time used), the same rule as H's E_fixed; chip_overhead.fraction_of_dynamic is applied to D1's
dynamic energy, to D2's non-update work and to H's E_digital alike.
Random numbers: one RNG unit (digital_RNG_E_per_bit_7nm, which is a per-sample cost including its lookup table) per
uniform drawn; D1/D2 draw one 16-bit word per attempt for site and threshold, plus the per-gap Poisson uniform.
Ranges: from results/phys/p4a_ranges.json (frozen, reviewed) where an entry exists. New entries go into
results/phys/p4b_ranges.json with page citations and labels (measured / projected / assumed): the mapping
tau_c = attempt_time, tau = r* tau_c; the clock-source MTJ dwell range (a slower device; assumed if unsourced) and its
bias power; the transition detector, latch and gating per cell; the input/coupling circuit per cell; E_cell_write and
settling for pinning a p-bit state (not the P4a pair-unit E_bias_write); routing factor; memory energy for a 256 KB
vector if not covered.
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
Secondary: the 2017-device and 1 ns cases; Hamming-count write-back; 1 ASIC engine; N = 256; FPGA p-bit side (test bed); cost shares; break-even P_cell
at R_E = 1; the time numbers of section 6.
Descriptive only: per-site scaling of each cost with L^2 at fixed N (exact grows as 2^(L^2); D1, D2, H roughly
linearly, though the N needed may grow).

## 8. Reading rules (fixed now)
- R_E median above 10: no energy case for H on this world.
- 1 to 10: not favourable on this world; next = a larger world where the exact filter is out of reach and the digital
  PF's attempt count grows, guided by the scaling result. Recorded now as the decision.
- Below 1: a model-based energy advantage of H over the tested comparators on this world under the section 2
  assumptions; P2 may start on this world. Claim limited as in section 9. If H's critical path outside propagation
  (section 6) is not small against the gap, the claim also states that H needs buffering and adds that latency.
- Secondary results can only lower the verdict (P4a convention).

## 9. What this does not claim
No measured hardware. Latched cells modelled as in section 2, with ideal spread and couplings; all hardware and latency
numbers are conditional on these unmeasured cells. Any R_E below 1 is relative to the eligible comparators only;
larger-block Boyen-Koller, loopy belief propagation and expectation propagation were not tested in H1, and the 2x2
block filter missed the rule narrowly (sensor 0.121), so the accuracy case for a PF on this world is itself marginal. Device spread, coupling errors and correlated noise are not
modelled; they would change accuracy.

## 10. Stop rules
- Counts fail to reproduce the stored H1 outputs: stop and fix the counter.
- No tau/tau_c on the grid passes the accuracy check: H is not eligible; stop and report.
- A needed range has no source: label it assumed with a reason, or drop the item with an explicit zero and a reason;
  never fit a range to a desired result.
- After the ranges are frozen, no range changes; later changes are labelled departures.
