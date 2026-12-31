# Consultation 2: hybrid design and the next world (2026-12-31)

## Why the weightless physical update is set aside
The Bayes update at an observation is instantaneous; a physical chain can only relax at its device rate.
P1c already measured this: with the correction running in world time at s x the free rate, C2 at N -> infinity
gives Delta/G 0.50 / 0.26 / 0.16 / 0.13 for s = 1 / 3 / 10 / 30. A single device type runs at one rate (s = 1);
s > 1 must steal chip time, which is what failed the P4a timing gate. Prior work for weightless continuous control
(feedback particle filter, 1302.6563; finite-state survey 2301.00935) is kept as option B for later.

## Proposed design (H): p-bits predict, a small digital unit weights and resamples
- Each particle is a p-bit chain running the world's generator freely between observations (as P1d members do;
  this is an exact draw from the transition kernel, so the accuracy of the bootstrap filter carries over).
- At an observation a digital unit reads each chain's state (5-bit latch), computes the likelihood weight (lookup),
  and resamples (systematic resampling), writing the selected states back as the chains' new initial states.
- No correction pulse; no steep rates; every move probability is that of the free generator (within the circuit
  range; to be checked).
- On the 32-state world its accuracy is already known: A2b needs N = 128 for Delta/G <= 0.1 (P4a). Its cost there
  cannot win: the weighting alone (128 weights + resampling) is comparable to the exact filter (~4.6k ops).
  So H must be costed in a world where exact filtering is expensive.

## The next world (to choose)
Requirements: exact filtering cost grows fast with size; the transition is local (so a p-bit chain can run it with
nearest-neighbour couplings); a bootstrap filter with modest N still tracks; the exact filter remains computable at
the smallest sizes as the reference (or a large-N filter is the reference).
Candidates:
- W1: K interacting objects on a 1-D ring of M cells with exclusion (state space C(M,K)); exact cost ~ C(M,K)^2
  per step dense, or sparse generator ~ C(M,K) x K per Euler step.
- W2: a 2-D grid M x M with a non-separable landscape (state space M^2); exact by sparse uniformization ~ M^2 per
  step x steps; cheaper than W1 and may not separate p-bits from digital.
- W3: an Ising-type field that changes in time (Glauber dynamics on L x L spins observed noisily at a few sites);
  state space 2^(L^2); exact impossible beyond small L; p-bits run the Glauber dynamics natively.
Leaning: W3 (native for p-bits, exponential state space, Glauber is exactly what p-bits do), with W1 as backup.
Question for P4b: at equal accuracy (against exact at small L, against a large-N reference beyond), what are the
time and energy of H versus the cheapest conventional filter (bootstrap PF on CPU/ASIC, which must simulate the
Glauber dynamics digitally)?

## Questions
1. Is H the right design to carry forward, or is there a weightless physical update we are missing?
2. Which world (W1 / W2 / W3) and why; what reference and accuracy target?
3. Prior work on particle filters whose proposals come from a physical or analog sampler (p-bits, sMTJ, stochastic
   computing), and on filtering a Glauber-dynamics Ising field.
