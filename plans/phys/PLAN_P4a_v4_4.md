# PLAN P4a v4.4 — Time and energy estimate for the P1d configuration (before P2)

Status: v4.4, design frozen 2026-12-31 (JST); numeric ranges file pending review. Revised after review rounds 1-6 (separate Claude x5, ChatGPT x4, Gemini x2);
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
  E_sMTJ = (32 x P_cell + 31 x P_edge) x [ sum over members (T_free + T_pulse + T_set,member)
           + sum over forward samples (T_free + T_set,fwd) ]  +  E_fixed,
where T_set is the settling time of the bias writes of that chain in that observation (pulse programming and restoring
for members, initialisation for forward samples). f_eff's dead-time fraction covers only per-attempt dead time
(readout of each attempt); per-write settling is this separate T_set term, counted once;
where P_cell = sMTJ bias + its CMOS driver/comparator + its bias input, P_edge = a pair unit with its bias input;
shared DACs, distribution and control are in E_fixed only (no double counting);
T_free = chip time of one gap, T_pulse = chip time of the pulse, E_fixed = section 5 overhead.
All 1,088 chains exist simultaneously (no hardware reuse) in the primary case; a reuse case (fewer physical chains,
longer chip time) is reported as secondary. The sMTJ chip's controller, clock, leakage and peripheral static power are
charged on the same basis as the CPU/FPGA/ASIC system overheads.
Forward samples are assumed power-gated outside their gap; a sensitivity case without power gating
(all 1,088 chains powered for the whole per-observation critical-path latency, the same quantity reported with the gate) is reported. A duty-cycle sensitivity (bias off between uses) is reported.
FPGA p-bits are modelled by whole-device power x wall time at the clock needed, P_FPGA (memory, RNG, routing,
control included) from measured or vendor-estimated board/device power, not by a per-bit power times a bit count.
Chip time: T_free and T_pulse follow from the device clock defined next.

Device clock and dynamics (fixed now, primary). Each chain runs its continuous-time chain by uniformization. For a
chain in one segment (a member's free run, a member's pulse, or a forward sample's gap), Lambda = the largest exit rate
of that chain's generator in that segment (the code's rates are k0*exp(-dE/2), pulse energies clipped at ECLIP = 30, so
pulse Lambda can reach about e^15 x k0; each C2 member has its own pulse generator, set by its latched cell and tau, so
Lambda_pulse differs per member and per observation). With f_eff = the device's usable attempt rate (attempt rate
reduced by the dead-time fraction for settling and readout; dead time is applied once, here, and not charged again as
extra time), the chip time of a segment of chain time t is T = Lambda x t / f_eff, and the attempt count is Lambda x t,
computed exactly. The pulse speed relative to the free run is therefore not a free parameter: it is set by f_eff /
Lambda_pulse. Each change of a chain's generator (one per member per observation for the pulse, and back) is a bias
change and is charged a settling time and the bias writes below. The forward samples use exactly the free generator
kappa*Q_beta started from the latch (as in the P1d code), so their Lambda equals the free Lambda; this is checked in code.
How an attempt becomes a device action: at each attempt one categorical draw is made at the active cell i over
{move left, move right, stay} with probabilities Q_{i,i-1}/Lambda, Q_{i,i+1}/Lambda and the remainder (a valid
uniformization; only the two pair units adjacent to the active cell take part, so no two moves can fire at once). Each
pair unit (i, i+1) holds two directional biases, set by one write (both directions together); per member per
observation that is 31 pair-unit writes for the pulse and 31 to restore the free biases; forward samples
use the free biases written once. All are counted writes.
Physical devices per chain (fixed): 32 cell p-bits that hold the one-hot state, plus 31 pair units that perform the
joint move (turn j on and i off) with the accept probability above. Power: 32 x P_cell + 31 x P_edge per chain, both
powered for the same chain-role times. A joint two-bit flip is not a standard sMTJ p-bit; the primary case assumes such
a pair unit exists (optimistic). Pessimistic secondary: two single flips through a non-one-hot intermediate state,
with rejected intermediates charged as attempts; like all secondaries it can only lower the verdict.

Encoding: one-hot only (32 p-bits per chain, local moves between neighbouring active cells). The binary Gray-code
encoding of v1 is dropped: a single bit flip reaches non-neighbouring cells and would need higher-order couplings.
With one active cell per chain, the attempt count is Lambda x t; no per-bit sequential or parallel schedule applies.

## 5. Items counted on both sides
p-bit side, per observation:
- free running and pulse of N members (T_free + T_pulse above);
- forward samples: N*m chains each running one whole gap from the latch; whether members or forward samples
  dominate is left to the attempt counts (not assumed);
- fan-out: N*m initialisations from latches (writes, with their settling time, which also enters the chip time and
  the feasibility gate), N latch writes;
- pulse bias programming per member: 31 pair-unit bias writes for the pulse and 31 to restore (see device clock), with
  the tau-dependent term computed per member;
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
  on the fixed grid N in {8, 16, 32, 64, 128, 256, 512, 1024}; if no N on the grid reaches Delta/G <= 0.095, A2 is not
  eligible as the denominator with a sample/histogram readout (no exact-kernel mixture), lambda
  chosen by the same protocol on development landscapes 7-12; N increased until Delta/G <= 0.095; the optimal-proposal
  variant K(x,.)p(y|.) is outside the comparator selection (not implemented here) and is not used as a denominator.

Counting: attempts = Lambda x chain time, computed exactly per chain and segment from the frozen P1d runs (outputs must match
stored P1d results). Accepted-move counters are kept only to check the code (forward samples via a sim_probes=True run,
agreement in distribution only).

## 6. Combining ranges (fixed now)
Each uncertain number is drawn log-uniformly from its stated range; 10,000 Monte Carlo draws; report median and
5-95% of R_E. No product of extremes. This is a sensitivity convention, not a probability statement. Before any count is run, every range (P_cell parts,
P_edge, dwell/attempt time, settling, readout, FPGA power, Horowitz figures, CPU system factor, ASIC peripheral share,
dead-time fraction) is written as numbers with a page/table citation in results/phys/p4a_ranges.json, committed,
and shown to the reviewers; the commit hash is recorded here and nothing in it changes after counting starts. Each range is
labelled measured / projected / assumed. Numbers that come from the same device (dwell time, bias power, driver
power) are drawn jointly from one device draw (correlated), not independently. The same central estimate (median)
is used for every reading rule. Each range is checked against the paper text (page or table) before freezing.

## 7. Outcomes
Primary: R_E = energy per observation (sMTJ p-bit) / energy per observation (cheapest conventional filter reaching
Delta/G <= 0.095), median and 5-95%.
Secondary: the same for FPGA p-bits; break-even device power P* and break-even per-update energy e* at R_E = 1; the
share of each cost item; chip-time feasibility (the gate in section 8,
with the device clock).
Descriptive only (extrapolation, no claims): how each cost scales with the number of cells M, using the current
counts; this is the explicit criterion for choosing the next world.

## 8. Reading rules (fixed now, same median for all)
- R_E median > 10: no hardware case for this configuration in this world; next step = change the world (larger or
  high-dimensional state), not P2.
- 1 <= R_E median <= 10: "change the world, not P2". Recorded now as the decision (no override); any later change is
  labelled a departure from this plan.
- Feasibility gate (applies before any favourable reading): the world has no physical time, so the gate is stated as
  rates: with the same device draw, the chip time per observation computed with f_eff (members' free run and pulse, forward samples in parallel,
  bias changes) is reported, and the pulse must take less chip time than the free run it interrupts (P1c: the correction
  must be fast relative to the world; the primary bound is pulse chip time <= 1/10 of the gap's chip time). Aggregation (fixed): per observation, the
  pulse chip time is the maximum over the 64 members (Lambda_pulse differs per member), including settling, and is
  compared with that observation's own gap chip time; the deciding number is the median of this ratio over observations
  and landscapes, reported with the fraction of observations failing. The ratio Lambda_pulse x delta / (Lambda_free x
  gap) does not depend on the device except through settling, so the gate is mainly a property of the algorithm. Reported with it (same
  aggregation: median over observations and landscapes): the full critical-path latency per observation (member pulse
  programming, settling, pulse evolution, restoring free biases, latch, forward-sample initialisation and settling,
  readout), stating which steps run in parallel and which in sequence; and the shortest observation interval in seconds the hardware supports, with initialisation, pulse programming, settling and
  readout all inside that interval. If the median
  draw is infeasible, the configuration cannot receive a favourable verdict whatever its energy.
- R_E median < 1 and feasible: P2 may proceed on this world, with the claim limited to "under the counted model with ideal forward
  samples; device errors and set-up time not modelled".
- Secondary results (no power gating, duty cycle, reuse, pessimistic pair move, FPGA p-bits, other comparator
  realisations) are reported in full as sensitivity results. For the verdict of this plan they can only lower it, never
  raise it (a conservative pre-registered convention, not a statement that they are evidence against the primary case);
  a secondary that looks better is reported and may motivate a separate plan. A favourable reading must survive the
  no-power-gating case. The primary case is optimistic about the pair unit; any conclusion keeps that assumption.
- FPGA results are reported but do not decide; a digital p-bit is a test bed, not the physical claim.

## 9. What this does not claim
No measured hardware. No claim that p-bits are needed. R_E < 1 would be a conditional, model-based energy advantage,
not a hardware advantage; device errors, calibration, coupling implementation and peripheral overhead remain limits. Energies are literature ranges multiplied by counts. The
32-cell world is small and the exact filter is expected to be cheap; saying so is part of the result.
