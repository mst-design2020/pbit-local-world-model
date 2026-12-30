# PLAN P4a v4 — Time and energy estimate for the P1d configuration (before P2)

Status: draft v4, 2026-12-31 (JST). Revised after reviews 1-3 (separate Claude x2, ChatGPT x2, Gemini x2);
see reviews/P4a_review_log.md. Not frozen. No computation beyond counting has been run.

## 1. Question (one)
For the configuration that reached the P1d gate (C2 members, N = 64, m = 16 forward samples per member, fast
correction pulse, readout R6; Delta/G = 0.095 on landscapes 61-84), what is the energy per observation on
(a) a digital p-bit implementation (FPGA) and (b) a projected stochastic-MTJ (sMTJ) p-bit implementation,
relative to the cheapest conventional filter that reaches at least the same accuracy on the same landscapes?
Only the platform varies. The algorithm, world and accuracy target are fixed by P1d.

Comparator selection rule (fixed now): the eligible conventional set is {exact filter by eigenbasis, exact filter by
uniformization, bootstrap particle filter A2 with a histogram readout}, each costed on a CPU, a small fixed-point FPGA
design, and a projected fixed-point digital ASIC at the same technology node as the projected sMTJ chip (built from
Horowitz operation and memory energies plus the same peripheral/static share as the sMTJ chip). The denominator is the lowest-energy member of this set
that meets the accuracy rule below on landscapes 61-84. The exact filter (Delta/G = 0) is not chosen merely because it is
exact; if it is the cheapest, the comparison is conservative (against a strictly more accurate method) and is labelled so.

Accuracy rule: a method qualifies if its median Delta/G over landscapes 61-84 is <= 0.095 (the P1d value). The
fraction of landscapes with Delta/G <= 0.1 is reported beside it (P1d: 62%). P1d passed narrowly (95% interval
[0.073, 0.105]), so the p-bit configuration is marginal on accuracy before any energy factor is applied.

## 2. Why now
P2 adds hardware on top of this configuration. If the configuration is far more expensive than a conventional filter,
adding parts cannot fix that; the world must change first (a state space where exact and particle filtering are costly).
Two of three P1d reviewers recommended this order.

## 3. Device and arithmetic numbers (each enters as a range with source; checked against the paper text before freezing)
- Aadit et al. 2026, arXiv:2606.25313: 1e6 p-bits on 18 FPGAs, about 1e12 updates/s (digital). System energy is not
  given in the abstract; FPGA power will be taken from the paper body or vendor data sheets, stated as a range.
- Singh et al. 2024, Nat. Commun., arXiv:2304.05949: sMTJ p-bit replaces up to ~1e4 transistors with ~100x less energy
  (transistor-level projection, not a measurement).
- sMTJ fluctuation times and bias currents: Sidi El Valli & Kent 2025, arXiv:2509.13458, and the sMTJ device literature
  (to be verified; static power per device as a range).
- Photonic p-bits, arXiv:2511.04300: 2.7e9 flips/s, 4.9 nJ/flip (upper-cost reference).
- Arithmetic and memory access energy: Horowitz, ISSCC 2014.
- Removed from v1: arXiv:2503.10302 as a source of energy per flip (its abstract gives none; misattributed in v1).
- 2110.02481 (sparse Ising machine on FPGA) to be verified before use.

## 4. Energy model (fixed before counting)
sMTJ p-bits are modelled by power x time, not by accepted moves, with time split by chain role:
  E_sMTJ = b x P_cell x [ N x (T_free + T_pulse) + N*m x T_free ]  +  E_fixed,
where b = 32 p-bits per chain, P_cell = per-cell power = sMTJ bias + its CMOS driver/comparator + its bias input;
per-edge coupling (31 neighbour pair units and the one-hot inhibition node per chain) is P_edge x 32 per chain, added to
b x P_cell; shared DACs, distribution and control are in E_fixed only (no double counting);
T_free = chip time of one gap, T_pulse = chip time of the pulse, E_fixed = section 5 overhead.
All 1,088 chains exist simultaneously (no hardware reuse) in the primary case; a reuse case (fewer physical chains,
longer chip time) is reported as secondary. The sMTJ chip's controller, clock, leakage and peripheral static power are
charged on the same basis as the CPU/FPGA/ASIC system overheads.
Forward samples are assumed power-gated outside their gap; a sensitivity case without power gating
(all 1,088 chains powered for T_free + T_pulse) is reported. A duty-cycle sensitivity (bias off between uses) is reported.
FPGA p-bits are modelled by whole-device power x wall time at the clock needed, P_FPGA (memory, RNG, routing,
control included) from measured or vendor-estimated board/device power, not by a per-bit power times a bit count.
Chip time: T_free and T_pulse follow from the uniformization attempt counts above and the fastest rate the chain must resolve: the free generator's largest exit rate (kappa x D/h^2 scale)
and the pulse generator (energies up to ECLIP = 30), with the pulse required to run 10-30x faster than the free run
(P1c). The mapping from the continuous-time Markov rates to the device is: the largest rate the chain must resolve
is assigned to the device's attempted-update rate (from the device dwell time range, e.g. tens of ns to us for tunable
sMTJs), plus settling after bias changes and readout latency; T_free and T_pulse follow in seconds.

Device dynamics (fixed now, primary): the chains are run as continuous-time chains by uniformization at the true
largest rate they must resolve. The code's rates are k0*exp(-dE/2) with pulse energies clipped at ECLIP = 30, so pulse
rates can reach about e^15 x k0; the attempted-update count per observation is the uniformization rate x chain time,
counted exactly, and is what the device must deliver. This keeps the P1d accuracy (the same Markov chain) and charges the
full attempt count. A discrete-time p-bit schedule with clipped rates is a different algorithm and is out of scope.
One-hot neighbour move: a move from cell i to i+1 is a pair update (turn i+1 on and i off together) driven by one
attempt of a two-p-bit unit; it is charged as 2 p-bit attempts. This is the optimistic choice and is stated as such.

Encoding: one-hot only (32 p-bits per chain, local moves between neighbouring active cells). The binary Gray-code
encoding of v1 is dropped: a single bit flip reaches non-neighbouring cells and would need higher-order couplings.
Attempted updates per unit chain time are counted for one-hot with sequential and with colour-parallel schedules;
the sequential count is the primary (fixed now), the parallel one is reported as secondary.

## 5. Items counted on both sides
p-bit side, per observation:
- free running and pulse of N members (T_free + T_pulse above);
- forward samples: N*m chains each running one whole gap from the latch (J_fwd ~ J_free); these dominate
  (about 1024 x 21 vs 64 x (21 + J_pulse) accepted moves) — stated up front;
- fan-out: N*m initialisations from latches (writes), N latch writes;
- pulse bias programming per member: 32 energies per member per observation (LUT/DAC writes), including the
  tau-dependent term;
- likelihood: 256 exponentials + bin sums per observation (shared with baselines, counted on both sides);
- RNG energy (FPGA: LFSR/xoshiro per update; sMTJ: none beyond static power);
- N*m counter increments, normalisation, lambda smoothing, output of the prediction;
- interconnect for fan-out and latch distribution, synchronisation, state readout, reset (P1d listed fan-out and
  routing as unmodelled); each with its range or an explicit zero with a reason.
Conventional side:
- exact filter: minimum over realisations; primary = precomputed eigenbasis (two 32x32 matrix-vector products + 32
  exponentials + likelihood + normalisation, about 2-3k operations), uniformization reported only if cheaper;
  energies for a CPU and for a small fixed-point FPGA design. Horowitz figures are operation-level references, so the
  CPU case also carries a system range (memory hierarchy, vectorisation, static/idle power share) and the FPGA case its
  whole-design power, as for the p-bit FPGA.
- particle filter A2 (bootstrap proposal: free propagation, likelihood weights, resampling): re-run on landscapes 61-84
  on the fixed grid N in {8, 16, 32, 64, 128, 256, 512, 1024} with a sample/histogram readout (no exact-kernel mixture), lambda
  chosen by the same protocol on development landscapes 7-12; N increased until Delta/G <= 0.095; a variant with the
  optimal proposal K(x,.)p(y|.) is charged at the exact filter's cost or more, so it never undercuts the exact filter.

Counting: J_free and J_pulse from the frozen code with counters (outputs must match stored P1d results); J_fwd
analytically from the propagator (expected jumps over the gap), checked against a sim_probes=True run (different RNG
stream, so only agreement in distribution is required).

## 6. Combining ranges (fixed now)
Each uncertain number is drawn log-uniformly from its stated range; 10,000 Monte Carlo draws; report median and
5-95% of R_E. No product of extremes. This is a sensitivity convention, not a probability statement. Before any count is run, every range (P_cell parts,
P_edge, dwell/attempt time, settling, readout, FPGA power, Horowitz figures, CPU system factor, ASIC peripheral share,
pulse speed-up within 10-30x) is written as numbers with a page/table citation in results/phys/p4a_ranges.json, committed,
and shown to the reviewers; the commit hash is recorded here and nothing in it changes after counting starts. Each range is
labelled measured / projected / assumed. Numbers that come from the same device (dwell time, bias power, driver
power) are drawn jointly from one device draw (correlated), not independently. The same central estimate (median)
is used for every reading rule. Each range is checked against the paper text (page or table) before freezing.

## 7. Outcomes
Primary: R_E = energy per observation (sMTJ p-bit) / energy per observation (cheapest conventional filter reaching
Delta/G <= 0.095), median and 5-95%.
Secondary: the same for FPGA p-bits; break-even device power P* and break-even per-update energy e* at R_E = 1; the
share of each cost item; chip-time feasibility (the pulse must complete within the gap at 10-30x the free-run rate,
given device flip times).
Descriptive only (extrapolation, no claims): how each cost scales with the number of cells M, using the current
counts; this is the explicit criterion for choosing the next world.

## 8. Reading rules (fixed now, same median for all)
- R_E median > 10: no hardware case for this configuration in this world; next step = change the world (larger or
  high-dimensional state), not P2.
- 1 <= R_E median <= 10: "change the world, not P2". Recorded now as the decision (no override); any later change is
  labelled a departure from this plan.
- Feasibility gate (applies before any favourable reading): the world has no physical time, so the gate is stated as
  rates: with the same device draw, the required attempt rate (uniformization rate, including the pulse at 10-30x the
  free-run rate) must not exceed the device's attempted-update rate after settling and readout. Reported with it: the
  shortest observation interval in seconds the hardware supports, with initialisation, pulse programming, settling and
  readout all inside that interval. If the median
  draw is infeasible, the configuration cannot receive a favourable verdict whatever its energy.
- R_E median < 1 and feasible: P2 may proceed on this world, with the claim limited to "under the counted model with ideal forward
  samples; device errors and set-up time not modelled".
- Secondary results (no power gating, duty cycle, colour-parallel schedule, reuse, FPGA p-bits, other comparator
  realisations) can only lower a verdict, never raise it; a favourable reading must also survive the no-power-gating case.
- FPGA results are reported but do not decide; a digital p-bit is a test bed, not the physical claim.

## 9. What this does not claim
No measured hardware. No claim that p-bits are needed. R_E < 1 would be a conditional, model-based energy advantage,
not a hardware advantage; device errors, calibration, coupling implementation and peripheral overhead remain limits. Energies are literature ranges multiplied by counts. The
32-cell world is small and the exact filter is expected to be cheap; saying so is part of the result.
