# Consultation result: redesign after P4a (2026-12-31)

- ChatGPT: A first, defined as tempered sequential assimilation (each slice exactly 1/K of the log-likelihood,
  no silent discarding at limits); r_max from the device transfer function, frozen before P1e (the probability floor
  alone gives max log-odds ~10.6, not a rate ceiling). Prior work: van Leeuwen et al. review (tempering), FPF, sMTJ
  Gibbs hardware 2024, Tohoku feedforward BN with MTJ p-bits 2023, Faria et al. No precedent combining all three.
- Gemini: A first with a pre-registered pivot to B if Delta/G > 0.1 at N <= 64, m <= 16; r_max from the frozen P4a
  floor and the timing gate; little p-bit work on recursive filtering.
- Separate Claude (checked code/phys/p1c.py pair_energy, p1b.py gen_from_energy):
  * The steep rates come mostly from the short-time prior term d^2 h^2 / (4 D kappa tau), not the likelihood
    (likelihood step <= ~3.3 at the 99th percentile; prior term 63 at the 99th, Poisson gaps make tau tiny).
    Slicing the likelihood misses the main cause.
  * gen_from_energy uses k0 exp(-dE/2): unbounded downhill rates. Use bounded rates (Glauber/Metropolis,
    k0 min(1, e^-dE)) and floor tau (tau_eff = max(tau, tau_min)) or merge close observations.
  * A in world time was partly tested in P1c (0.50/0.26/0.16/0.13 at s = 1/3/10/30); tempered pulses were worse in P1b.
  * Recommends A0 first: the exact population (N -> infinity) result with bounded rates and the device floor
    (run_C(inf=True) already exists), cheap; members only if A0 passes. B next, C last.
  * Even a perfect update leaves ~31k free/forward attempts per observation; on 32 states it cannot win on energy
    (needs < ~3.5 pJ per attempt with every other cost zero). Passing would show the update can be built, not cheaper.
  * Prior work: Kim, Taghvaei, Chen, Mehta, FPF for collective inference (2010.06655); Taghvaei & Mehta survey
    (2301.00935, finite-state gain); Buesing et al. 2011 (rate-limited neural sampling). No p-bit sequential filtering.

## Decision (mine, under the standing authorization)
Next: plan P1e = A0, population level, same 32-state world. The member update becomes hardware-buildable
(bounded rates, every move probability within the frozen circuit range, tau floored); the one question is whether
the exact population update under those limits still reaches Delta/G <= 0.1. Limits derived from the frozen P4a
ranges, frozen before running. Members only if A0 passes; B (feedback-type control) if it fails.

# Consultation 2 result (hybrid design H and next world), 2026-12-31
All three: carry H forward (p-bits run the transition as particle proposals; a digital unit weights and resamples);
world W3 (Glauber-dynamics Ising field observed noisily at a few sites), W1 backup, drop W2.
- Fairness (all three): the comparator is a digital bootstrap PF running the same Glauber transition (CPU, FPGA,
  same-node ASIC, i.e. a digital p-bit); the question becomes whether a physical proposal is cheaper than a digital
  one at equal accuracy, including readout, write-back (about L^2 set operations per copied chain), latching,
  synchronisation and resampling routing. Not "hybrid is new" (analog PF hardware exists).
- Separate Claude: light cone (with few sensors a smart filter simulates only the region near them; allow both
  sides the same); run near the critical temperature (mean-field/TAP filters work at high T, inferred); block PF
  (Rebeschini & van Handel 1301.6585) if sensors grow with L; ESS pre-check with N <= 256 before costing; exact
  reference at L = 3-4, large-N PF beyond; second score at distance 2-3 from sensors.
- ChatGPT: check finite-time propagation, device mismatch and correlations, not assume them; score posterior
  marginals (RMSE over sites) plus predictive log score, threshold set at small L and frozen; N L^2 units.
- Gemini: compare H's digital weighting with A2b on the 32-state baseline first; matched-accuracy target from the
  reference, not an arbitrary constant.
- Prior work: Neural particle filter 2017; EPFL analog PF; EURASIP 2005 resampling hardware; sMTJ p-bit hardware
  (2304.05949, Nat Commun 2024); Dutt et al. learning Ising dynamics; 1405.4164 kinetic Ising hidden states.
雅也 chose H on the card (2026-12-31 02:45 JST).

# PLAN H1 reviews
v1: all three revise (separate Claude: pass near-certain -> cheap baselines). v2: ChatGPT proceed; Gemini, separate
Claude revise (near-exact neighbourhood filter, specs). v2.2: Gemini proceed; separate Claude: radius-0 = mean field.
v2.3: separate Claude proceed, Gemini proceed, ChatGPT one clarification (block update with several sensors) -> v2.4.

## H1 result review (2026-12-31)
- OSF text: ChatGPT and Gemini "fix first" (selection-rule disclosure, narrower title; cheap-filter pass rule, v2.4 notes, commit) -> fixed -> both "enter as is". Registered osf.io/87w5x.
- Result write-up RESULT_H1_1231.md: separate Claude "fix first" (6 wording fixes, all numbers and the decision verified by recomputation) -> fixed; Gemini "accept as is"; ChatGPT "fix one reporting detail" (name the reverse-pass mechanism) -> fixed -> "accept as is".
