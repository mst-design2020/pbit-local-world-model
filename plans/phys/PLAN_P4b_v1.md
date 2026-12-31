# PLAN P4b v1 — Time and energy of the hybrid particle filter on the H1 world

Status: v1 draft, 2026-12-31 (JST). Not reviewed, not frozen. No counting has been run.
Prior work: plans/phys/先行研究_P4b_ハイブリッド粒子フィルタ_1231.md. Predecessors: P4a (plans/phys/RESULT_P4a_1231.md,
"change the world, not P2"), H1 (osf.io/87w5x, plans/phys/RESULT_H1_1231.md, reading (a)).

## 1. Question (one)
On the H1 primary world (L = 4 periodic Ising field, Glauber dynamics at beta_c, m_obs = 4 sensors, q = 0.05,
r_obs = 0.5; evaluation seeds 101-124), what is the energy per observation of the hybrid filter H
(stochastic-MTJ p-bits run the particles' Glauber dynamics between observations; a digital unit computes weights and
resamples) relative to the cheapest conventional filter that meets the H1 accuracy rule (median Delta/G at most 0.1 on
both the sensor and the hidden-site score)? Only the platform of the propagation step varies; the algorithm (bootstrap
PF), N and the world are fixed by H1.

N (fixed now): N = 128, the smallest passing N in H1. N = 256 is reported as secondary.

## 2. Why this mapping is natural, and the assumption it rests on
Each particle is one 4x4 network of 16 p-bits with nearest-neighbour couplings J = 1 (periodic), 2,048 p-bits for
N = 128. A p-bit that updates at the random times of its own Poisson clock (rate 1/tau) and sets its state by the
heat-bath rule P(s_i = +1) = sigmoid(2 beta h_i), h_i = sum of neighbour states, flips at rate
(1/tau) / (1 + exp(beta dE_i)), which is the H1 world's Glauber rate with k0 = 1/tau. The asynchronous p-bit network is
therefore an exact implementation of the H1 proposal kernel, given ideal devices. The hybrid PF then has the same
accuracy as the H1 PF at the same N (Delta/G 0.050 / 0.072 at N = 128); no new accuracy run is needed.
Assumptions stated, not tested here: ideal sigmoid, no device-to-device spread of tau or of the bias, independent
clocks, no correlated noise, exact coupling weights. One world time unit equals tau of chip time.

## 3. Comparators (selection rule fixed now)
Eligible conventional set: {exact filter by uniformization on the 2^16 states (sparse; the H1 reference code),
bootstrap PF N = 128 with exact Glauber proposals by the random-site clock (H1 code)}. Mean-field and block filters failed the H1 accuracy rule
and are not eligible. Each eligible method is costed on a CPU, a fixed-point FPGA design, and a projected fixed-point
digital ASIC at the same node as the projected sMTJ chip (7 nm figures as in P4a). The denominator is the lowest-energy
member of this set. The exact filter is not preferred for being exact; if it is cheapest the comparison is labelled
conservative.

## 4. Counts (from the frozen H1 code on evaluation seeds 101-124, no new randomness in the filter)
Re-run the H1 primary combination with counters added; the stored H1 outputs must be reproduced (equality checked) so
the counts belong to the evaluated runs. Per observation k and seed:
- gap_k (world time since the previous observation);
- PF (digital): number of attempts of the random-site Poisson clock per particle in the gap (the H1 code draws
  Poisson(16 x gap) attempts per particle; each attempt = choose a site, one neighbour sum, one exponential or table
  lookup, one uniform, one compare, a possible flip), summed over particles;
  likelihood 128 x 4 channel factors; normalisation; systematic resampling (128 draws on one uniform); copies of
  16-bit states for resampled slots;
- hybrid (p-bit side): powered device time = 2,048 x gap_k x tau; device attempts = 2,048 x gap_k (one per tau per
  p-bit, uniformization rate 1/tau per site, which is the largest exit rate of the site); readout of 2,048 bits at the
  observation; state writes after resampling = number of p-bits whose value differs between the old and the new
  particle in each slot (Hamming count), with one settling time per written network; digital weights and resampling
  as on the PF side;
- exact filter: number of uniformization terms K_k used for the gap (H1 code, same truncation), each term one sparse
  matrix-vector product on 65,536 states with 16 neighbours plus the diagonal; vector memory traffic (65,536 x 8 bytes
  read and written per term); the likelihood and normalisation over 65,536 states.

## 5. Energy model (fixed before counting)
Hybrid H per observation:
  E_H = 2,048 x P_cell x T_prop  +  N_write x (E_bias_write)  +  2,048 x E_read  +  E_digital(weights, resampling,
        copies routing)  +  E_fixed,
  P_cell = bias current x V_supply + comparator static power + coupling/input circuit static power (one per p-bit, it
  forms beta h_i from 4 neighbours); T_prop = gap_k x tau. Power gating outside the gap: none (the networks run during
  the whole gap). E_fixed: controller, clock, leakage and peripheral static share, charged on the same basis as for the
  ASIC filter (P4a rule).
Digital PF per observation: op counts x per-op energies (ASIC, 7 nm ranges from P4a), RNG per random number, memory
accesses for particle states (2,048 bits) and rates; CPU: op counts x system energy per op (P4a range); FPGA: whole-
device power x wall time at the clock needed (P4a rule).
Exact filter: as the digital PF, with the counts of section 4 (multiply-adds and memory traffic dominate).
All ranges are taken from results/phys/p4a_ranges.json (frozen, reviewed) where an entry exists. New entries (coupling
input circuit per p-bit; state write for a 16-bit network copy if different from E_bias_write; memory energy for a
512 KB vector if the P4a memory range does not cover it) go into results/phys/p4b_ranges.json with page citations and
labels (measured / projected / assumed), are shown to the reviewers, and are frozen before any count is run.
Combining: log-uniform draws, 10,000 draws, device-group numbers drawn jointly (P4a section 6). Report median and 5-95%.

## 6. Time (feasibility gate, fixed now)
Chip time of the propagation for gap_k is gap_k x tau. The per-observation critical path outside propagation is:
readout of 2,048 bits, digital weights and resampling, writing the resampled states, settling. The gate: the median
over observations and seeds of (critical path outside propagation) / (gap_k x tau) must be at most 1/10 (P1c/P4a
convention: the correction must be fast relative to the world). If it fails, H cannot receive a favourable verdict
whatever its energy. Reported with it: the digital PF's wall time per observation on the ASIC and CPU, and the shortest
mean observation interval in seconds each platform supports.

## 7. Outcomes
Primary: R_E = E_H / E(cheapest eligible conventional filter), median and 5-95% over range draws, per observation
averaged over observations and seeds.
Secondary: R_E with the FPGA p-bit side (digital p-bits; test bed, does not decide); N = 256; the share of each cost
item; break-even P_cell at R_E = 1; the time gate value.
Descriptive only (no claim): how each cost scales with the number of sites L^2 at fixed accuracy, using the current
per-site counts (exact grows as 2^(L^2); PF and H roughly linearly in L^2 at fixed N, though N needed may grow).

## 8. Reading rules (fixed now, same median for all)
- Time gate fails: no favourable verdict; record which step dominates the critical path.
- R_E median > 10: no hardware case for H on this world.
- 1 to 10: not favourable on this world; next step = a larger world where the exact filter is out of reach, with the
  scaling result as the guide. Recorded now as the decision.
- R_E median below 1 and the gate passes: H has a model-based energy advantage on this world under ideal devices;
  P2 (self-tuning of the device rate to the world) may start on this world. Claim limited as in section 9.
- Secondary results can only lower the verdict, never raise it (P4a convention).

## 9. What this does not claim
No measured hardware. Ideal p-bits (section 2). R_E below 1 would be a conditional, model-based energy advantage of the
propagation step on a 16-site world, not a hardware result. Device spread, coupling errors, calibration and correlated
noise would change accuracy and are not modelled; P2 or a later plan must test them.

## 10. Stop rules
- Counts fail to reproduce the stored H1 outputs: stop and fix the counter, do not estimate.
- A needed range has no source: label it assumed with a reason, or drop the item with an explicit zero and a reason;
  never fit a range to a desired result.
- After the ranges are frozen, no range changes. Any later change is a labelled departure.
