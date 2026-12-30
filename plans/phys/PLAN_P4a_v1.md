# PLAN P4a v1 — Time and energy estimate for the P1d configuration (before P2)

Status: draft v1, 2026-12-31 (JST). Not frozen. No computation beyond counting has been run.

## 1. Question (one)
For the configuration that reached the P1d gate (C2 members, N = 64, m = 16 forward samples per member,
fast correction pulse, readout R6; Delta/G = 0.095 on landscapes 61-84), what are the energy and time per
observation on (a) a digital p-bit implementation (FPGA), (b) a projected stochastic-MTJ p-bit implementation,
compared with (c) conventional filters that reach the same or better accuracy on the same world:
the exact 32-cell Bayesian filter (CEIL_M) and the particle filter A2 (Delta/G <= 0.1 at N ~ 8, P1b)?

Only one thing varies: the platform the same algorithm runs on. The algorithm, the world and the accuracy target are fixed by P1d.

## 2. Why now
P2 adds hardware (rate/temperature/window adaptation) on top of this configuration. If the configuration is far
more expensive than a conventional filter even under optimistic device numbers, adding parts in P2 cannot fix that;
the world would have to change first (state space too large for exact or particle filtering). Two of three reviewers
of P1d (separate Claude, Gemini) recommended this order.

## 3. Prior work used for device numbers (to be checked against the papers before freezing)
- Aadit et al. 2026, arXiv:2606.25313: 1,000,000 p-bits on 18 FPGAs, 1e12 updates/s (digital p-bits).
- Nikhar / Aadit et al. 2025, arXiv:2503.10302: FPGA p-computer throughput and energy per flip; projected sMTJ / custom-chip numbers.
- Aadit et al. 2022, arXiv:2110.02481: sparse Ising machine on FPGA, flips/s scaling linearly with p-bits.
- Singh et al. 2024, Nat. Commun. (arXiv:2304.05949): CMOS + sMTJ p-bits; an sMTJ p-bit replaces up to ~1e4 transistors with ~100x less energy.
- Sidi El Valli & Kent 2025, arXiv:2509.13458: tunable sMTJ fluctuation times 29 ns - 2.3 us.
- Photonic p-bits 2025, arXiv:2511.04300: 2.7e9 flips/s, 4.9 nJ/flip (included as an upper-cost reference).
- Conventional arithmetic energy: Horowitz, ISSCC 2014 (pJ per add/multiply and per memory access).
- FPGA / GPU particle-filter implementations (to survey: per-particle update cost).
Every number enters as a low / central / high range with its source; no single number is hard-coded.

## 4. What is counted (from existing P1d runs; no new learning or tuning)
Per observation, on the frozen P1d setup (landscapes 61-84, primary regime):
- J_free: cell moves per member during free running (measured median ~21 per tau_obs, range 8-35, from the generator).
- J_pulse: cell moves per member during the correction pulse (member time 3 tau_obs).
- J_fwd: cell moves per forward sample (one interval from the latch).
- Latch writes (N per observation) and readout counts (N*m increments).
Totals: E_events = N*(J_free + J_pulse) + N*m*J_fwd, counted exactly by re-running the frozen code with counters
(same seeds, outputs must match the stored P1d results bit for bit).

## 5. Conversion from cell moves to p-bit updates (the main assumption)
A cell move of the coarse chain is not one p-bit update. Two encodings are bracketed, not chosen:
- one-hot (32 p-bits per member, local moves only): updates per accepted move u in [2, 32] depending on scheduling;
- binary (5 p-bits per member, Gray code so neighbouring cells differ in one bit): u in [1, 10].
Range for u is stated per encoding; results are reported for both. Building and testing the p-bit circuit is not
part of P4a (that would be a separate experiment).

## 6. Costs
- p-bit platforms: energy = E_events * u * e_update (+ latch and pulse-energy loading costs, counted as memory writes);
  time = (E_events * u / parallel updates per second), with parallelism limited by members (independent) and by the
  device flip time.
- Exact filter: one propagation of a 32-vector over a random interval (uniformization; tridiagonal generator), one
  likelihood multiply, one normalisation; operation counts measured from the code, energy from Horowitz ranges, for
  CPU and for a small fixed-point FPGA design.
- Particle filter A2 at N = 8 (and at the N that matches Delta/G = 0.095): propagation by the same jump counts,
  weights, resampling.

## 7. Outcomes
Primary: ratio R_E = energy per observation (p-bit platform) / energy per observation (best conventional filter),
for each platform, as low / central / high from the ranges in 3 and 5.
Secondary: real-time margin = (physical time per observation available, set by device flip time and J) vs the
time each method needs; break-even per-update energy e* at which R_E = 1.
Descriptive only: how each cost would scale with the number of cells M under the same accuracy, by formula
(exact filter O(M) per step for a 1-D local generator, O(M^2) dense; p-bit cost from the P1d counts), clearly
marked as extrapolation, no claims.

## 8. Stop / reading rules (set before counting)
- S1: if even the optimistic sMTJ range gives R_E > 10 against the exact filter, the conclusion is
  "in this world there is no hardware case for the P1 configuration"; the next step is to change the world to one
  where exact and particle filtering are costly (larger or high-dimensional state), not P2.
- S2: if R_E < 1 for the central sMTJ numbers against both conventional filters, P2 may proceed on this world.
- Otherwise (between): report the ranges and the main driver (u, e_update, or forward-sample count); P2 is not started
  until a decision with the user.
- The digital (FPGA) result is reported but is not expected to win; a digital p-bit is a test bed, not the physical claim.

## 9. What this does not claim
No measured hardware. No claim that p-bits are needed. Energy numbers are literature ranges multiplied by counts.
The 32-cell world is small; an exact filter is expected to be cheap here, and saying so is part of the result.
