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
