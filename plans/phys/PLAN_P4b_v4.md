# PLAN P4b v4 — Energy of the hybrid particle filter on the H1 world

Status: v4.6 (design frozen 35ec5ee43) with ranges-review edits made before any count: clarifications (2 x comparator
static, multicast gather architecture) plus one added secondary (measured bias current), which can only lower the verdict. 2026-12-31 (JST). v4.6 writes the energy model in N and the E traffic by word width (ChatGPT, v4.5); v4.5 takes ChatGPT's 4 changes to v4.4; v4.4 takes the separate Claude's 3 changes to v4.3; v4.3 takes the separate Claude's 3 and ChatGPT's 4 changes to v4.2 (Gemini: proceed as is on v4.2); v4.2 takes ChatGPT's 5 and Gemini's 4 changes to v4.1; v4.1 took the separate Claude's 5 changes to v4. v4 revised after the v3 reviews of the separate Claude (9 changes), ChatGPT (5 blocking
issues) and Gemini (4 blocking issues); log in plans/phys/reviews/P4b_review_log.md. Design frozen; ranges frozen (results/phys/p4b_ranges.json v1.0). No counting has been
run. Prior work: plans/phys/先行研究_P4b_ハイブリッド粒子フィルタ_1231.md. Predecessors: P4a (RESULT_P4a_1231.md,
"change the world, not P2"), H1 (osf.io/87w5x, RESULT_H1_1231.md, reading (a)).

## 1. Question (one)
On the H1 primary world (L = 4 periodic Ising field, Glauber dynamics at beta_c, m_obs = 4, q = 0.05, r_obs = 0.5),
what is the energy per observation of the hybrid filter H (stochastic-MTJ p-bit cells run the particles' Glauber
dynamics between observations; a digital unit weights, resamples and writes the states back) relative to the cheapest
conventional filter that meets the H1 accuracy rule (median over world seeds of Delta/G at most 0.1 on both the sensor
and the hidden-site score, filter replicates averaged before the ratio as in H1)? Only the platform varies; the
algorithm (bootstrap PF with systematic resampling), N and the world are fixed by H1. N = 128 (smallest passing N in
H1); N = 256 secondary.

## 2. Cell design, its kernel, and an accuracy check before counting
Units: in H1 each site has its own attempt rate k0 = 1 (the code's random-site clock has total rate 16 k0 and picks a
site uniformly), and a site is set to a fresh heat-bath value at each attempt. One world time unit = 1/k0.

Design (fixed): a latched, Poisson-clocked heat-bath p-bit cell. Each cell has
- a clock source: a second superparamagnetic MTJ at zero bias with equal up and down dwell rates, so that its
  transitions form a Poisson process of rate 1/tau, and a transition detector that emits a pulse at each transition
  (free-running, no rearming). arXiv:2412.10317 shows exponential switching delays after a current step, not this
  free-running mode, so state-independent equal dwell rates are a device assumption (labelled). Secondary in the
  accuracy check: dwell asymmetry 1:2 (a renewal clock, not Poisson), reported, can only lower the verdict;
- a sampler: an sMTJ telegraph process with rates r_up = p / tau_c and r_down = (1 - p) / tau_c, p = sigmoid(2 beta
  h_i), h_i = sum of the 4 neighbour cells' latched outputs (+1/-1), so the total rate is constant and tau_c =
  1/(r_up + r_down) is its autocorrelation time at every bias. The alternative (a symmetric Arrhenius tilt, total rate
  depending on |h|) is not modelled: it changes the per-site update rate with |h| and so is a different kernel from H1's,
  not only a shorter lag; the constant-total-rate form is a device assumption. That the P4a bias mechanism (input voltage on a series NMOS) gives these rate-tilted dynamics with
  a lag of order tau_c is a device assumption (labelled);
- a latch that takes the sampler's value only at the cell's clock events and holds it otherwise; an input/coupling
  circuit per cell including the fan-out wiring to the 4 neighbours.

Kernel. With fixed neighbours, the sampler's value at a clock event equals its value at the previous event with
probability m = E[exp(-gap/tau_c)] = tau_c / (tau + tau_c) and is otherwise a fresh draw from sigmoid(2 beta h_i). So
each cell performs heat-bath updates at rate 1/(tau + tau_c): it is the H1 Glauber kernel with
  k0_eff = 1 / (tau + tau_c),
exactly, except for the lag of about tau_c with which the sampler follows a change of h_i after a neighbour flips.
World time t therefore takes chip time t (tau + tau_c). Only the lag is a kernel error; it is what the accuracy check
measures.

Write-back synchronises both stored values of a cell: the sampler is pinned to the written value and released, and the
latch is set to the same value, so no stale sampler state carries over (section 5 costs both writes). After release the
clocks stay gated for a settle of 3 tau_c (sampler relaxes under its new bias); this settle is outside propagation time.

Accuracy check (before any count). The H1 PF code at N = 128 with only the propagation step replaced by a simulation of
this cell network (Poisson clocks, telegraph samplers with lag, latches, write-back of sampler and latch, gated settle),
using the H1 world and filter streams (4 filter replicates per world seed, averaged before the ratio, as in H1).
- Simulator unit test first: with fixed neighbours, the measured per-site heat-bath update rate must be within 1% of
  1/(tau + tau_c) at each grid ratio, and the measured sampler transition rate within 1% of 2 p (1 - p) / tau_c.
- Code check: the ideal control (same code, tau_c -> 0, fresh heat-bath draws at the Poisson clock times) on
  seeds 101-124 must agree with the stored H1 PF at N = 128 (per-seed values in results/phys/h1_eval_runs.json). Test,
  fixed now, for each score: the paired bootstrap 95% interval (10,000 resamples of the 24 world seeds, the same seeds
  in both) of median(control) - median(stored) must lie inside [-0.02, +0.02] (an equivalence margin of one fifth of
  the 0.1 gate). The streams differ, so exact reproduction is not expected; the interval accounts for the uncertainty of
  both results through the per-seed pairing. This uses no r* and no comparator. If it fails, stop and fix the code.
- Ideal control on the selection and confirmation sets: if it fails there although the code check passed, this is
  reported as "N = 128 not robust on new seeds", not as a code fault. Fallback fixed now: N = 256 for H and for D1/D2
  (E is unaffected), the whole selection repeated once at N = 256; if the ideal control also fails at N = 256, stop and
  report.
- Grid fixed now: tau / tau_c in {1, 3, 10, 30, 100}.
- Selection seeds 201-224: new worlds generated with the H1 primary parameters and length; their prior and exact-filter
  references are computed with the frozen H1 code before any cell or D1 run. They choose r*: the
  smallest grid ratio that passes and above which every larger grid ratio also passes.
- Confirmation seeds 225-248 (also new, generated and referenced the same way): r* is locked on 201-224 and only tested
  here. If it fails, H is not eligible and the plan stops with that result (no move to another ratio).
- r* is locked before any accuracy or count is run on the counting seeds 101-124 (the code check above is exempt: it
  uses no r* and no comparator). Accuracy on 101-124 is then reported
  descriptively only; it does not change r*.
"Ideal parts" is kept only for device spread and coupling accuracy.

tau_c is the P4a thermal-sMTJ attempt_time draw (0.3-3 us). This is conservative for H: if attempt_time is a mean
dwell time or a full telegraph period, the true tau_c is 2-4 times shorter. tau = r* tau_c. Device cases (secondary,
reported, never used for the verdict): the 2017 measured junction (slower, with its own power; power and dwell time
treated jointly) and the 1 ns speculative case (single devices near 10 ns have been reported, e.g. arXiv:2010.14393,
but no circuit-level array).
Bias range: the needed probabilities sigmoid(2 beta_c h), |h| at most 4, lie in [0.028, 0.972], far from the tail
probabilities (about 1e-13) that the P4a bias circuit could not produce. That the circuit reaches this range with an
exact sigmoid is a device assumption, not verified here.

## 3. Comparators (selection rule fixed now)
Eligible conventional set:
- (D1) digital bootstrap PF, N = 128, with the H1 random-site clock in fixed point: one Poisson draw per particle per
  gap (inversion of Poisson(16 gap_k) against a per-observation CDF: one uniform plus about 16 gap_k compares), then
  per attempt a 4-bit site index, a 5-entry table of 12-bit acceptance thresholds (dE takes 5 values), a 12-bit
  uniform and a compare. Precision ladder: 12 bits; if that fails, 16 bits; if that fails, floating point (float32).
  The rung is chosen on 201-224 (the first rung passing) and locked; it is then tested on 225-248. If it fails there,
  D1 (and D2, same kernel) is not eligible (no move to another rung). Because such an exclusion could favour H by
  chance, R_E is then also computed with D1 and D2 at the locked rung; the verdict uses the larger of the two R_E
  values and both are reported (a reading below 1 may not rest on this exclusion). All of this happens before the counting seeds are
  touched. If none passes, D1 is not eligible. Costed on CPU, FPGA and ASIC;
- (D2) the same kernel as D1 (random-site clock; sweep-ordered Gibbs is a different kernel without an H1 accuracy
  result and is excluded), with digital_ASIC_E_per_pbit_update_7nm replacing "threshold lookup + threshold uniform +
  compare"; D2 still draws the 4-bit site index and the per-gap Poisson uniform, and pays state memory, weights,
  resampling and marginals as D1. ASIC only (the per-update entry is an ASIC figure). chip_overhead.fraction_of_dynamic
  is not applied to the per-update entry (it already includes links at its high end; P4a note) but is applied to D2's
  other digital work;
- (E) the exact filter by uniformization on the 2^16 states. The H1 code is float64; E is costed in 32-bit fixed
  point, a labelled assumption that favours E (conservative for H). Tolerance: the H1 1e-13 is stricter than needed, so
  a loose variant is eligible: grid 1e-2 to 1e-10 by decades and 1e-13, in 32-bit fixed point, scored against the
  float64 H1 exact run; the largest tolerance passing on 201-224 is locked and then tested on 225-248. If no 32-bit
  version passes on 201-224, or the locked one fails on 225-248, E is costed as float64 at 1e-13 (the reference itself,
  which passes by construction and needs no selection), with its own float64 architecture (section 5). So E is always
  eligible but never at an accuracy it did not reach. Costed on CPU, FPGA and ASIC.
Mean-field and block filters failed H1 and are not eligible. The denominator is chosen within each range draw: the
minimum over the eligible {D1: CPU, FPGA, ASIC; D2: ASIC; E: CPU, FPGA, ASIC} of the total energy over all
observations and seeds 101-124.

## 4. Counts (frozen H1 code on seeds 101-124, counters added; stored H1 outputs must be reproduced exactly)
Per observation k and seed:
- gap_k;
- D1/D2: attempts per particle (Poisson(16 x gap_k), as the H1 code draws them), summed; uniforms and their bit
  widths (site index, threshold, per-gap Poisson, one resampling uniform per observation); likelihood N x 4 channel
  factors; normalisation; systematic resampling; the gather of parent states (N destination slots, each reading one
  parent's 16 bits; duplicates allowed); hidden-marginal estimate (N x 12 accumulations);
- H (16N cells in N networks; 2,048 and 128 at N = 128): sampler telegraph transitions, counted as the actual transitions of the simulated telegraph process (which
  includes the lag after neighbour changes), in propagation and settle; the fixed-bias stationary rate 2 p (1 - p) /
  tau_c is used only as a check of the simulator; clock events per cell (16N x gap_k x (tau + tau_c) / tau expected, counted in the cell simulation); latch
  changes (each drives 4 neighbours' input circuits); powered propagation time 16N x gap_k x (tau + tau_c); settle
  3 tau_c per gap; snapshot of 16N bits; write-back (section 5); the same digital weights, resampling uniform,
  resampling and marginal estimate as D1;
- E: uniformization terms K_k per gap (H1 code at the chosen tolerance), each a sparse product on 65,536 states with 17
  nonzeros per row (rates recomputed on the fly from the state's 4-neighbour sums; a stored rate table, about 9 MB,
  is charged instead only if cheaper), the accumulation out = out + w v, the traffic of the state vectors (each 65,536 words of w
  bytes, w = 4 for 32-bit fixed point (256 KB) and w = 8 for the float64 fallback (512 KB); every read and write
  below is a w-byte access, charged with the matching SRAM factor), likelihood, normalisation and the hidden marginals over 65,536 states. Traffic per term follows
  the section 5 schedule: the product reads v 17 times per state (one per nonzero class, no caching) and writes the new
  vector once per state from the lane-local accumulators (once per block); the series accumulation, fused into the
  same pass, reads and writes the running result once per state.

## 5. Energy model (fixed before counting)
All counts and architectures are parameterised by N and written out for N = 128: H has 16N cells in N networks (2,048
at N = 128) with N write ports; the digital filters have N engines; the gather crossbar is N to N; likelihood N x 4,
marginals N x 12; T_halt's digital step uses N lanes. Under the N = 256 fallback of section 2 every N-dependent item
uses N = 256 (4,096 cells, 256 engines), on both sides.
H, per observation:
  E_H = 16N x   P_on x gap_k x (tau + tau_c)                  (propagation, full power)
      + 16N x   P_on x 3 tau_c                                (settle, clocks gated, sampler bias on)
      + 16N x   (P_gateable x leak_frac + P_ungated) x T_halt   (halt)
      + 16N x   E_gate                                        (gate and ungate, per cell per observation)
      + n_clock x E_clock_event + n_latch_change x E_latch_drive
      + n_sampler_transition x E_sampler_transition            (event-driven dynamic energy)
      + E_snapshot + E_writeback + E_digital
      + P_static_chip x T_wall                                (E_fixed)
- P_on = P_gateable + P_ungated; P_gateable = sampler bias + clock-source bias + 2 x comparator static (sampler comparator and clock
  transition detector) + input/coupling static; P_ungated = latch hold and gating circuit leakage.
- E_clock_event: clock-MTJ transition, detector pulse, latch capture. E_latch_drive: one latch change driving the 4
  neighbours' input circuits. E_sampler_transition: one telegraph transition of the sampler (its comparator output
  toggling into the latch input). New p4b entries (or an explicit zero with a reason).
- T_halt = snapshot + digital step + write-back write time (pin and latch set). It excludes the 3 tau_c settle, which is
  its own term, so no interval is counted twice. The digital step runs on the D1 ASIC architecture below (N lanes,
  1 GHz), so the snapshot and digital times are computed deterministically from the counts and the fixed clock; the
  write time comes from the sampled settling range within each draw. No circular dependence.
- T_wall = gap_k (tau + tau_c) + 3 tau_c + T_halt; P_static_chip (the P4a chip_overhead static_W) runs over all of it.
- E_snapshot: a simultaneous latch of all 16N bits, their readout (E_read per bit) and moving them to the digital
  unit (interconnect_E_per_bit x 16N).
- E_writeback (primary, conservative): all 16 cells of every slot whose new state is not its own old state are written,
  each write covering both the sampler (pin and release, E_cell_write) and the latch (E_latch_write); writes run in
  parallel across the N networks (one write port each; one write time per observation, inside T_halt); plus the gather network:
  an N-source to N-destination crossbar with fan-out moving 16-bit states, and the broadcast of the parent indices
  (interconnect_E_per_bit x bits x routing_factor.gather; the gather is a multicast: one N-to-1 multiplexer tree per
  destination fed by a broadcast of every source state; plus the mux and broadcast-buffer switching energy,
  routing_factor.gather_logic). Secondary: Hamming-count writes.
- E_digital: likelihood, normalisation, resampling uniform, resampling and marginals at the D1 ASIC per-op energies.
- chip_overhead.fraction_of_dynamic (the P4a sMTJ-chip value) is applied to all of H's on-chip dynamic energy:
  E_gate, E_clock_event, E_latch_drive, E_sampler_transition, E_snapshot, E_writeback (with the gather) and E_digital, just as it is applied
  to all of D1's and E's dynamic energy.
Digital comparators:
- ASIC (7 nm, 1 GHz). D1 and D2: N engines, one per particle, one attempt per cycle. E: 128 multiply-accumulate
  lanes working on a block of 128 consecutive states (same high 9 bits); v is split into 128 banks by the low 7 bits of
  the state index. For each block the 17 nonzero classes (diagonal and the 16 single-bit flips) take one cycle each:
  for the diagonal and flips of bits 7-15 each lane reads its own bank (another aligned block); for flips of bits 0-6
  lane l reads bank l XOR 2^j, a permutation, so every class is conflict-free. The 7 XOR permutations need a 128-lane
  permutation network, charged per word moved as interconnect_E_per_bit x bits x routing_factor.permutation. out is held in
  lane-local accumulators and written once per block. Wall time = sum over terms of 512 blocks x 17 cycles plus the
  likelihood and marginal passes. 32-bit version: three 256 KB buffers. Float64 version (if used): three 512 KB
  buffers (1.5 MB), 64-bit accesses and float64 operations at the labelled scale factors, same schedule. Static power: P4a chip_overhead static_W over the wall time used, the same rule as
  H's E_fixed; static_W is not scaled with engine count (this favours the digital side, conservative for H).
  chip_overhead.fraction_of_dynamic is applied to D1's and E's dynamic energy and to D2's non-update work.
- CPU: op counts x P4a system energy per op (whole system, no extra overhead).
- FPGA: whole-device power (P4a conventional_FPGA_filter.P_device_W) x wall time; architecture fixed: D1 with N
  engines; E with 32 lanes on blocks of 32 states, v banked by the low 5 bits, the same conflict-free class schedule
  (flips of bits 0-4 by XOR permutation), wall time = sum over terms of 2,048 blocks x 17 cycles; at the P4a FPGA clock
  range; state vectors in on-chip block/ultra RAM (768 KB for 32-bit, 1.5 MB for float64; a device with that RAM is
  assumed). No extra overhead.
- Random numbers (both sides), primary: every uniform is charged once (one LFSR word), at digital_uniform_E_per_sample
  (new p4b entry: low = the LFSR-only 23 fJ of Singh et al. 2024 Fig. 4b, high = 3x that, labelled assumed for
  wiring), with the threshold lookup and compare charged as separate ops. The LUT-inclusive Singh figures are not used
  for D1, to avoid charging the lookup twice. Checked: Singh's "energy required to produce one random bit" (PDF p.7)
  is one p-bit output per 1 GHz clock cycle from a 32-bit PRNG (Fig. 4 caption; supplementary XV.B, PDF p.24), i.e.
  one word per sample; recorded as a labelled note in the p4b ranges file (23 fJ is for a 32-bit LFSR, which
  slightly overcharges D1's 16-bit word, in H's favour by at most about 2x on that term). Charging
  per bit of the uniform is reported only (it raises the digital cost, so it favours H). D2's
  threshold uniform is inside its per-update entry and is not charged again.
Ranges: from results/phys/p4a_ranges.json (frozen, reviewed) where an entry exists. New entries go into
results/phys/p4b_ranges.json with page citations and labels (measured / projected / assumed): the mapping
tau_c = attempt_time, tau = r* tau_c; clock-source MTJ bias power; detector, latch, gating (leak_frac, E_gate) and
event energies (E_clock_event, E_latch_drive, E_sampler_transition); input/coupling circuit static; E_cell_write, E_latch_write and settling;
routing factor; digital_uniform_E_per_sample; labelled scale factors from 16-bit fixed point to float32 and float64
for operations and SRAM accesses on ASIC, FPGA and CPU (needed only if D1's float32 rung or E's float64 fallback is
used; under float64 E's buffers are 3 x 512 KB = 1.5 MB and the FPGA RAM assumption becomes 1.5 MB); SRAM energy per 32-bit access for the E buffers if not in P4a.
Reviewed and frozen before any count.
Combining: log-uniform draws, 10,000 draws, device-group numbers drawn jointly (P4a section 6).

## 6. Time (reported, not a gate)
Both sides are compared offline: each processes the recorded observation stream, H at the speed its devices set and
the digital side at its fixed clock. Reported per range draw, with medians and the 90th percentile over observations:
T_halt relative to gap_k (tau + tau_c); each digital filter's wall time per observation; and for both, the largest
observation rate each could follow in real time. These do not decide this plan; a real-time question would be a
separate plan.

## 7. Outcomes
Primary: R_E = (total energy of H over all observations and seeds 101-124) / (total energy of the cheapest eligible
filter over the same observations), computed within each range draw; median and 5-95% over draws.
Secondary (each can only lower the verdict): clock dwell asymmetry 1:2; measured bias current (14-20 uA for clock and
sampler, Singh et al. 2024 Supp. Table 1); H at N = 256 against the N = 128
denominator (dropped if the N = 256 fallback of section 2 is in use). Reported but not used for the verdict: the
2017-device and 1 ns cases, Hamming-count write-back, FPGA p-bit side (test bed), cost shares (including the gather's share), break-even P_on at
R_E = 1, the time numbers of section 6.
Descriptive only: per-site scaling of each cost with L^2 at fixed N (the exact filter grows exponentially in L^2, with
polynomial factors; D1, D2 and H roughly linearly, though the N needed may grow).

## 8. Reading rules (fixed now)
- R_E median above 10: no energy case for H on this world.
- 1 to 10: not favourable on this world; next = a larger world where the exact filter is out of reach and the digital
  PF's attempt count grows, guided by the scaling result. Recorded now as the decision.
- Below 1: a model-based energy advantage of H over the tested comparators on this world under the section 2
  assumptions; P2 may start on this world. Claim limited as in section 9. If T_halt is not small against the gap, the
  claim also states that H needs buffering and adds that latency.
- The secondaries listed as "can only lower the verdict" are applied in that direction only.

## 9. What this does not claim
No measured hardware. Cells modelled as in section 2 (clock, sampler dynamics, bias range and write-back are device
assumptions), with ideal spread and couplings; all hardware and latency numbers are conditional on these unmeasured
cells. Accuracy statements hold for the tested seed sets. Any R_E below 1 is relative to the eligible comparators
only; larger-block Boyen-Koller, loopy belief propagation and expectation propagation were not tested in H1, and the
2x2 block filter missed the rule narrowly (sensor 0.121), so the accuracy case for a PF on this world is itself
marginal. Device spread, coupling errors and correlated noise are not modelled; they would change accuracy.

## 10. Stop rules
- Counts fail to reproduce the stored H1 outputs: stop and fix the counter.
- The code check (ideal control on 101-124) fails: stop and fix the code. The ideal control fails on the new seeds at
  N = 128 and at N = 256: stop and report that N is not robust.
- No tau/tau_c passes on 201-224, or the locked r* fails on 225-248: H is not eligible; stop and report.
- A needed range has no source: label it assumed with a reason, or drop the item with an explicit zero and a reason;
  never fit a range to a desired result.
- After the ranges are frozen, no range changes; later changes are labelled departures.
