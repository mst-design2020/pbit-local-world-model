# Request for critical review, round 2: P1 plan v1 (2026-12-30)

Author: Masaya Kato (independent researcher). Prepared with Claude. Sent separately to ChatGPT, Gemini, Grok and a separate Claude instance.

In round 1 you (or the other reviewers) criticised our research map (https://github.com/mst-design2020/pbit-local-world-model/blob/claude/project-thread-w2pgdo/plans/phys/consult_phys_plan_1230.md). The main points were: the flip-rate/ρ ratio is true by construction; no Bayes ceiling; CPU reach is not a scientific stop rule; decisions confound sampler noise; the answer is still built in; the free-energy score is relabelling; narrow the scope. Below is the rewritten first experiment.

**Please be critical, no praise. Answer in English, under 500 words. End with one verdict: "proceed to pilot as is", "proceed after these fixes: ..." or "do not proceed because ...".**

Questions:
1. Does v1 fix the round-1 problems? Which ones are still open?
2. Can H1 (collapse onto Π1 = τ_mix/τ_w) actually fail with this design? Is leave-one-r-out cross-validation the right test, and is the margin approach sound?
3. Is the chip construction (one-hot with penalty A, neighbour coupling B, bias −β_c U, observations as decaying biases) still building the answer in? Is the readout window W, chosen per configuration on development seeds, a hidden degree of freedom that could fake a collapse?
4. Are the baselines (exact filter, prior, last observation, tuned exponential-forgetting filter, particle filter, restart Gibbs, independent noise, graded misspecification) sufficient and fair?
5. Is the descriptive mapping to device time and energy (§7) acceptable as stated, or does it overreach?

---

# P1 plan v1: does a continuously running p-bit tracker's error collapse onto one timescale ratio? (2026-12-30)

Status: plan only, nothing has been run. Written after round-1 reviews (`plans/phys/reviews/`). It replaces the P1 in `consult_phys_plan_1230.md`; P2–P4 stay on the map and are not started unless P1 gives a positive result.

## 0. What changed from the map, and why

| Round-1 point (who) | Change in v1 |
|---|---|
| A ratio of flip rate to ρ is true by construction (Claude) | The controlling variable is the chip's **measured** relaxation time τ_mix relative to the world's correlation time τ_w. τ_mix is varied at fixed flip rate through temperature and coupling strength, so collapse can fail. |
| No ceiling; "flat" cannot be told from "already optimal" (all) | Exact grid Bayes filter as ceiling; prior-only predictor as floor. Outcome = excess log loss over the ceiling. |
| "What a CPU can reach" is not a scientific stop rule (ChatGPT, Gemini) | Stop rules are about the tracker vs the ceiling. CPU and device numbers appear only in the descriptive mapping (§7). |
| Decision quality is confounded by sampler noise acting as exploration (Claude) | P1 measures prediction only. No decisions. |
| Binary approximation hand-picked; impossible predictions depend on encoding; single wrong-coupling point (Claude, ChatGPT, Gemini) | Chip energy is built by one stated rule from the world's potential (§3), not tuned. Wall cells exist in the encoding, so mass on them is measurable. Misspecification is graded continuously. |
| Must separate model tracking from merely following observations (ChatGPT) | Two observation regimes (sparse/noisy vs dense); a "no internal dynamics" control that only follows observations (§5). |
| Free-energy score is relabelling (all) | Removed from P1. It returns in P3 only with a defined temperature and ensemble, compared against calibrated entropy and proper scoring rules. |
| Narrow the scope (all) | P1 is one question with one primary hypothesis. |

## 1. Question

When a hidden particle moves in a known landscape and is observed with noise, a p-bit network that runs continuously, with each observation entering as a bias, produces a time-averaged occupancy that serves as its belief. **Does its excess predictive log loss over the exact Bayes filter fall onto one curve in Π1 = τ_mix/τ_w (at fixed observation regime), whatever combination of flip rate, temperature and coupling produced that τ_mix?** If so, how small must Π1 be to come within ε of the filter?

The second part is the design rule that device designers can use: required relaxation speed relative to the world's timescale.

## 2. World

- 1D segment of length L with reflecting walls, smooth potential U(x) made of a fixed number of Gaussian wells and barriers (drawn per seed from a stated distribution). Overdamped Langevin dx = −U′(x)dt + √(2T_w) dW. No inertia (scope stated; inertia is outside P1).
- τ_w is defined as the integrated autocorrelation time of the cell index under the world dynamics (measured, not assumed).
- Observations at Poisson times with rate 1/τ_obs: y = x + Gaussian noise σ_obs. Two regimes, fixed before running: R_sparse (τ_obs/τ_w and σ_obs such that the filter is clearly better than the last observation) and R_dense.
- A 2D replication (small box, coarse) is secondary and only run if the 1D primary result is positive.

## 3. Chip

- One p-bit per cell, M cells (M fixed, coarser than the filter grid). One-hot constraint as a pairwise penalty of strength A among all cells; neighbour coupling B between adjacent cells so that the active site can move by local flips; bias from the world potential h_i = −β_c U(x_i). This is the only construction rule; A, B and β_c are the knobs that set τ_mix.
- Observation y adds a bias −log p(y | cell i) to every cell at the moment it arrives, decaying with the chip's own dynamics (no explicit window).
- Updates: asynchronous continuous time; each p-bit has its own Poisson clock with rate r (flip attempt rate). Heat-bath rule.
- Readout: occupancy averaged with an exponential window W. W is a nuisance parameter: for each configuration it is chosen on development seeds from a grid tied to τ_w, then frozen. (W tuning is P2's topic; here it is fixed per configuration so that P1 isolates τ_mix.)
- τ_mix is measured per configuration as the integrated autocorrelation time of the active cell index with observations switched off (and, as a check, with observations on).

## 4. Design

- Factors: r (4 levels over two decades), and (A, B, β_c) combinations chosen so that τ_mix spans at least two decades at each fixed r, with overlapping τ_mix across different r. World: τ_w fixed per seed by T_w; two observation regimes.
- Development seeds (pilot) fix: W per configuration, the levels of A, B, β_c, ε, and N. Evaluation seeds are separate and used once.
- Outcome per run: mean excess log loss Δ = E[−log q_chip(true cell)] − E[−log p_filter(true cell)] at evaluation times, normalised by the floor gap G = E[−log p_prior] − E[−log p_filter]. So Δ/G = 0 means as good as the filter; 1 means no better than the prior.

## 5. Arms

- CHIP (main): as §3.
- CEIL: exact Bayes filter on a fine grid (≥ 8× M), true model.
- FLOOR: stationary prior of the world (no observations used after the start).
- LASTOBS: likelihood of the last observation only (follows observations, no model).
- EXPF: histogram filter with exponential forgetting, forgetting rate chosen optimally on development seeds (a standard tuned baseline).
- PF: bootstrap particle filter with N_p particles, several N_p (cost curve).
- RESTART: Gibbs sampler on the same chip energy, restarted from scratch at every observation and run for k sweeps (the standard "sample per step" design), several k.
- INDEP: independent noise of matched size added to CEIL (as in EX1).
- MIS(δ): chip built from a perturbed potential U + δ·η with η a fixed random smooth field; δ on a continuous grid; misspecification is reported as KL between the chip's and the world's stationary distributions.

## 6. Hypotheses and stop rules (to be frozen and registered on OSF after the pilot)

- **H1 (collapse, primary).** Within each observation regime, a model of Δ/G as a smooth function of log Π1 alone predicts held-out runs (leave-one-r-out cross-validation) with error no more than a margin m above a model that also gets r, A, B, β_c separately. Margin m fixed after the pilot.
- **H2 (design rule).** Π1* = largest Π1 at which Δ/G ≤ ε (ε fixed after the pilot, planned 0.1). Reported with a bootstrap interval, per regime. Descriptive.
- **Stop rule S1.** If no CHIP configuration reaches Δ/G ≤ ε in R_sparse, the continuously running design does not track this world well enough; stop the line and write that sentence.
- **Stop rule S2.** If H1 fails, Π1 is not the controlling variable; report which knob carries the extra effect and redesign before P2.
- **Stop rule S3.** If CHIP at its best is no better than LASTOBS in R_sparse, the chip is only following observations; stop.
- Secondary (descriptive): mass on wall cells and on jumps larger than the physical maximum within one observation interval; Δ/G vs KL under MIS(δ); CHIP vs RESTART and EXPF at equal Δ/G.

## 7. Descriptive mapping to time and energy (not a claim of advantage)

Using Π1* and the measured relation between r and τ_mix, compute the flip-attempt rate a device needs to stay within ε for world timescales τ_w from 1 µs to 1 s. Compare with published sMTJ rates (ns), the FPGA p-computer (Aadit et al. 2026) and our measured CPU single-core update rate (`code/hw/cpu_bench.py`), and with PF at equal Δ/G (time per update on CPU). Three-level sensitivity. This section only says where each implementation can keep up; it does not claim p-bits win.

## 8. Hand-set values (listed as the author requires)

Problem definition, frozen before evaluation: L, number and distribution of wells, T_w, M, filter grid size, observation regimes (τ_obs, σ_obs), ranges of r, A, B, β_c, W grid, ε, m, N, N_p list, k list, δ grid, seeds. None of these is tuned on evaluation seeds. The method itself has no self-tuning rule in P1.

## 9. Code reuse

Heat-bath update and operation counters from `code/dw/` and `code/ts/`; asynchronous Poisson clocks and the 1D world, filter and particle filter are new (small, NumPy + numba). CPU benchmark from `code/hw/`.

## 10. Risks stated in advance

- With correct couplings the expected result is "faster relaxation is better until it saturates". P1's value is not that shape but whether the curve collapses on Π1 and where Π1* lies relative to what hardware can deliver.
- The one-hot encoding with local moves may have its own slow modes (moving across barriers), making τ_mix depend on the landscape; this is measured, not assumed away.
- A 1D world is small; the claim is limited to it.
