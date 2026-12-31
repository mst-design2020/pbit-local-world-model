# PLAN P4a v2 — Time and energy estimate for the P1d configuration (before P2)

Status: draft v2, 2026-12-31 (JST). Revised after review 1 (separate Claude, 11 required changes; see
reviews/P4a_review_log.md). Not frozen. No computation beyond counting has been run.

## 1. Question (one)
For the configuration that reached the P1d gate (C2 members, N = 64, m = 16 forward samples per member, fast
correction pulse, readout R6; Delta/G = 0.095 on landscapes 61-84), what is the energy per observation on
(a) a digital p-bit implementation (FPGA) and (b) a projected stochastic-MTJ (sMTJ) p-bit implementation,
relative to the cheapest conventional filter that reaches at least the same accuracy on the same landscapes?
Only the platform varies. The algorithm, world and accuracy target are fixed by P1d.

Headline comparison: the exact 32-cell filter (CEIL_M), which has Delta/G = 0 by definition, so any R_E against it is
against a strictly more accurate method.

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
p-bit platforms are modelled by power x time, not by accepted moves:
  E = n_chains x b x P_dev x T_chip  +  E_fixed,
where n_chains = N + N*m = 1088, b = p-bits per chain, P_dev = power per p-bit (static bias for sMTJ; clock + logic +
RNG for FPGA), T_chip = chip time spent per observation, E_fixed = digital overhead items in section 5.
T_chip is set by the fastest rate the chain must resolve: the free generator's largest exit rate (kappa x D/h^2 scale)
and the pulse generator (energies up to ECLIP = 30), with the pulse required to run 10-30x faster than the free run
(P1c). T_chip = (free interval + pulse) expressed in device flip times through the attempted-update rate, not J.

Encoding: one-hot only (32 p-bits per chain, local moves between neighbouring active cells). The binary Gray-code
encoding of v1 is dropped: a single bit flip reaches non-neighbouring cells and would need higher-order couplings.
Attempted updates per unit chain time are counted for one-hot with sequential and with colour-parallel schedules;
the sequential count is the primary (fixed now), the parallel one is reported as secondary.

## 5. Items counted on both sides
p-bit side, per observation:
- free running and pulse of N members (T_chip above);
- forward samples: N*m chains each running one whole gap from the latch (J_fwd ~ J_free); these dominate
  (about 1024 x 21 vs 64 x (21 + J_pulse) accepted moves) — stated up front;
- fan-out: N*m initialisations from latches (writes), N latch writes;
- pulse bias programming per member: 32 energies per member per observation (LUT/DAC writes), including the
  tau-dependent term;
- likelihood: 256 exponentials + bin sums per observation (shared with baselines, counted on both sides);
- RNG energy (FPGA: LFSR/xoshiro per update; sMTJ: none beyond static power);
- N*m counter increments, normalisation, lambda smoothing, output of the prediction.
Conventional side:
- exact filter: minimum over realisations; primary = precomputed eigenbasis (two 32x32 matrix-vector products + 32
  exponentials + likelihood + normalisation, about 2-3k operations), uniformization reported only if cheaper;
  energies for a CPU (Horowitz ranges, including memory access) and a small fixed-point FPGA design.
- particle filter A2: re-run on landscapes 61-84 with a sample/histogram readout (no exact-kernel mixture), lambda
  chosen by the same protocol on development landscapes 7-12; N increased until Delta/G <= 0.095; cost of the
  optimal proposal K(x,.)p(y|.) per particle counted.

Counting: J_free and J_pulse from the frozen code with counters (outputs must match stored P1d results); J_fwd
analytically from the propagator (expected jumps over the gap), checked against a sim_probes=True run (different RNG
stream, so only agreement in distribution is required).

## 6. Combining ranges (fixed now)
Each uncertain number is drawn log-uniformly from its stated range; 10,000 Monte Carlo draws; report median and
5-95% of R_E. No product of extremes. The same central estimate (median) is used for every stop rule.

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
- 1 <= R_E median <= 10: default action is also "change the world, not P2", unless the user explicitly decides otherwise.
- R_E median < 1: P2 may proceed on this world, with the claim limited to "under the counted model with ideal forward
  samples; device errors and set-up time not modelled".
- FPGA results are reported but do not decide; a digital p-bit is a test bed, not the physical claim.

## 9. What this does not claim
No measured hardware. No claim that p-bits are needed. Energies are literature ranges multiplied by counts. The
32-cell world is small and the exact filter is expected to be cheap; saying so is part of the result.
