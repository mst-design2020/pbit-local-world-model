# P1 plan v2.5: does a continuously running p-bit tracker's error collapse onto one timescale ratio? (2026-12-30)

Status: plan only, nothing has been run. v2.1 adds §12 (round-3 fixes); v2.2 adds §13 (round-4 fixes); v2.3 adds §14 (round-5 fixes); v2.4 adds §15 (round-6 fixes); v2.5 adds §16 (round-7 definitions). v2 applies the round-2 reviews (all three: "proceed after these fixes"); see §11 for the list. Written after round-1 reviews (`plans/phys/reviews/`). It replaces the P1 in `consult_phys_plan_1230.md`; P2–P4 stay on the map and are not started unless P1 gives a positive result.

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

## 11. v2 changes (override the sections above where they differ)

**11.1 What this experiment is (ChatGPT).** The chip is given an encoded model of the world (potential and 1D topology). P1 tests whether a physically constrained, continuously running sampler with an encoded model can track the hidden state, and how fast it must relax. It is not a test of world-model discovery (that is P3).

**11.2 Observation bias law (Claude, Gemini).** Each observation y_k at time t_k adds ℓ_i(y_k) = log p(y_k | cell i) to the bias of cell i, multiplied by exp(−(t − t_k)/τ_b). Rule: τ_b = τ_w (the forgetting time implied by the encoded world model). Secondary sensitivity: τ_b ∈ {τ_w/4, 4τ_w}, reported, not used for H1. Consequence stated in advance: at infinite chip speed the occupancy converges to the distribution ∝ exp(−β_c U_i + Σ_k ℓ_i(y_k) e^{−(t−t_k)/τ_b}), which is an exponential-forgetting filter without a prediction step (arm EXPF_τw below). So the chip has two gaps: finite-speed gap (CHIP vs EXPF_τw) and model-form gap (EXPF_τw vs exact filter). Both are reported; H1 is about the total and, separately, about the finite-speed gap.

**11.3 Readout (all three).** Primary: one common rule for all configurations, W = τ_obs (mean observation interval). Secondary: W ∈ {τ_obs/4, 4τ_obs} and per-configuration W tuned on development seeds, all reported. Probabilities from occupancy use the Krichevsky–Trofimov estimator with effective sample count W/τ_mix: q_i = (n_i + 1/2)/(n + M/2), n_i = time in cell i within the window divided by τ_mix. Time spent in states that are not exactly one-hot is excluded from n_i and reported as a fraction.

**11.4 Admissible configurations (Claude).** (A, B, β_c) also change the chip's stationary distribution. Before the pilot, a configuration is admissible only if (i) the KL between the chip's stationary distribution over one-hot cells and the world's M-cell stationary distribution is ≤ 0.05 nats and (ii) the stationary mass outside one-hot states is ≤ 0.05. Both thresholds fixed now. The stationary KL is also entered as a covariate in a secondary model.

**11.5 Ceilings and floor (Claude, Gemini, ChatGPT).** Working ceiling CEIL_M: exact Bayes filter on the chip's own M cells with the M-cell discretised world dynamics. Reported also: CEIL_F on the fine grid; numerical check that doubling the fine grid changes mean log loss by < 0.001 nats. Normalisation uses CEIL_M: Δ/G with G = loss(FLOOR) − loss(CEIL_M). FLOOR = world's stationary distribution on M cells.

**11.6 Timescales (Gemini, Claude).** τ_mix is measured with observations on (primary, the regime in which the chip works) and off (reported). The two leading non-trivial eigenvalues of the chip's generator restricted to one-hot states (computable for M = 32) are reported to show whether one number describes the speed.

**11.7 H1 test (Claude, ChatGPT, Gemini).** Margin and threshold fixed now, before any pilot: ε = 0.1 (in Δ/G), m = ε/2 = 0.05 (mean absolute cross-validated error of Δ/G). Two hold-out schemes, both must pass: leave-one-(A, B, β_c)-combination-out, and leave-one-landscape-out. The comparison model gets r, A, B, β_c, observation regime and their pairwise interactions; both models are smooth regressions with the same penalty selected by inner cross-validation. Leave-one-r-out is dropped (with Poisson clocks, r only rescales time, so τ_mix ∝ 1/r by construction). Power: on the pilot, estimate the smallest knob effect (beyond Π1) the design can detect at 80% power; report it with the result and enlarge N if it exceeds m.

**11.8 Arms and budgets (all three).**
- LASTOBS replaced by PRIOR×LAST (stationary prior times last-observation likelihood).
- EXPF_τw: the infinite-speed limit of the chip (11.2). EXPF_opt: same form with forgetting time tuned on development landscapes only.
- MF (small M = 8, development check only): the chip's master equation solved exactly, separating single-trajectory averaging noise from dynamics error.
- RESTART and PF are compared at matched budget: flip attempts (or particle-propagation steps) per unit world time equal to CHIP's M·r, plus cost curves. PF reports effective sample size and is run up to the particle count where log loss stops changing.
- INDEP is kept only as a sanity check (independent noise added to CEIL_M with the size of CHIP's error), not as a competitor.
- Graded misspecification in two directions: potential MIS_U(δ) (stationary and one-step transition KL at matched interval reported) and rate MIS_τ (τ_b = c·τ_w, c graded).
- Stop rule S3 is tested against PRIOR×LAST and EXPF_opt: if CHIP at its best is no better than both, stop.

**11.9 §7 (all three).** Energy is dropped from P1. §7 becomes a feasibility table only: the effective decorrelation rate needed for Δ/G ≤ ε at world timescales from 1 µs to 1 s, the device flip-attempt rate that would give it (using the measured τ_mix–r relation for this M and landscape class only), next to published attempt rates (sMTJ; FPGA p-computer, Aadit et al., arXiv:2606.25313) and the measured CPU update rate. Flip-attempt rate is stated not to equal network sampling throughput (readout, bias injection and communication are not modelled).

**11.10 Unchanged.** Prediction only, no decisions. 1D world, overdamped. P2–P4 not started unless H1 holds and S1–S3 do not fire.

## 12. v2.1 changes after round 3 (override §11 where they differ)

**12.1 τ_mix (Claude; differs from ChatGPT, reason stated).** With observations on, a fast chip follows the world, so its autocorrelation stays near τ_w whatever its own speed; using that as Π1 would mix tracking with mixing. Primary: τ_mix = 1/λ₂, the relaxation time of the chip's generator on one-hot states with the bias frozen at the potential term (no observations); for M = 32 this is computed exactly. Reported: integrated autocorrelation with observations off and on. Multimode diagnosis (ChatGPT): if λ₃/λ₂ < 3 the configuration is flagged; a secondary H1 is run on flagged configurations alone.

**12.2 Readout without τ_mix (Claude, Gemini).** The KT count based on W/τ_mix is removed. q_i = (1 − λ)·o_i + λ·π_i, where o_i is the window-averaged one-hot occupancy and π the chip's stationary distribution, with λ = 1/(1 + W/τ_obs) (= 1/2 under the primary W = τ_obs). λ depends only on the observation regime, never on τ_mix, and is the same for every chip configuration and for EXPF_τw. Secondary: λ ∈ {0.1, 0.25}.

**12.3 EXPF_τw (Claude).** Defined as the infinite-speed chip: the distribution in 11.2, passed through the same W window and the same λ. It needs no chip and is computed first on development landscapes. If its Δ/G > ε in R_sparse, S1 fires by construction and the chip is not run; this is reported. Since CHIP is not expected to beat EXPF_τw, S3 is in effect a test against PRIOR×LAST; stated.

**12.4 τ_b (ChatGPT, Gemini).** τ_b = τ_w is a design choice that gives the chip the world's correlation time, not a derived optimum. τ_w is fixed per landscape by T_w and does not change between R_sparse and R_dense, and H1 is tested within each regime, so τ_b is constant across the configurations compared in H1. MIS_τ (τ_b = c·τ_w) remains secondary.

**12.5 H1 test, one rule (Claude, Gemini, ChatGPT).** Both models use the same function class: additive penalised smooth terms with the same penalty chosen by inner cross-validation, and the same landscape descriptors (barrier height in units of T_w, world spectral gap, number of wells). Π1 model: s(log Π1) + descriptors. Full model: the same plus s(log r), s(A), s(B), s(β_c) and the knob pairwise interactions; the Π1 model also gets s(log Π1)×descriptor interactions so both models have interaction terms. One hold-out scheme: grouped cross-validation leaving out one (landscape, knob combination) block at a time. Scoring is in the transition band only: runs whose Π1-only fitted Δ/G lies in [ε/2, 0.9]. H1 holds if the mean absolute error of the Π1 model is no more than m = 0.05 above the full model in that band and the two models' Π1* differ by less than a factor 2. Uncertainty by a bootstrap over landscapes (the independent unit); the power estimate in 11.7 uses landscapes as clusters.

**12.6 Admissibility (Claude, ChatGPT).** The stationary KL threshold is scaled to the size of the effect: KL ≤ 0.1·ε·G, with G measured on development landscapes. Reported: number of configurations excluded and their τ_mix distribution. Also reported: whether the admissible configurations at fixed r span τ_mix through more than one knob direction; if they do not, the result is stated as testing one direction only.

## 13. v2.2 changes after round 4 (override §12 where they differ)

**13.1 Readout smoothing (all three).** λ = 1/2 is withdrawn: it would cost a confident correct belief about 0.6 nats and could make S1 fire from the readout alone. Every arm, CEIL_M and FLOOR included, outputs q_i = (1 − λ)·p_i + λ/M with the same λ = 10⁻³, used only to keep log loss finite. Reported in addition: raw occupancy (λ = 0) with the fraction of evaluation times where the true cell had zero occupancy, and λ ∈ {10⁻², 10⁻⁴}.

**13.2 Effective relaxation time (Claude).** Single flips move between one-hot states through 0-hot and 2-hot states, so the generator restricted to one-hot states is not closed. τ_mix = 1/λ₂ of the exact generator on the subspace of states with at most two active bits (1 + M + M(M−1)/2 = 529 states for M = 32), with transitions out of it removed. The stationary mass of states with three or more active bits bounds the truncation error; a configuration is admissible only if that mass is ≤ 10⁻³ (added to 11.4).

**13.3 Scoring band (Claude, Gemini).** The band is fixed in log Π1 before evaluation, on development landscapes: the range of log Π1 where the binned median of the observed Δ/G (not any model's fit) lies in [ε/2, 0.9]. It is the same for both models.

**13.4 Several slow modes (ChatGPT).** λ₃/λ₂ and the first five eigenvalues are reported for every configuration as a diagnostic only. The separate H1 on flagged configurations (12.1) is dropped; there is one confirmatory H1.

## 14. v2.3 changes after round 5 (override §13 where they differ)

**14.1 Censored generator (all three).** In 13.2, "removed" means censored, not killed: a proposed flip that would create a third active bit is rejected (the chain stays where it is), so the rejected rate is added back to the diagonal. The resulting generator on the ≤2-active-bit subspace conserves probability (λ₁ = 0), satisfies detailed balance with respect to the Boltzmann distribution restricted to that subspace, and τ_mix = 1/λ₂ is a relaxation time, not an escape rate. Validation before the pilot: for M = 8 and M = 12 (256 and 4096 states) λ₂ of the censored ≤2-bit generator is compared with λ₂ of the full generator over all admissible (A, B, β_c); and for M = 32 the ≤2-bit and ≤3-bit (5,489 states) censored values are compared. If any relative difference exceeds 10%, τ_mix is taken from the ≤3-bit generator and this is reported.

**14.2 Misses and smoothing (Claude, ChatGPT).** H1 is evaluated at λ = 10⁻³ (primary) and must also hold at λ = 10⁻² and 10⁻⁴; if it holds only at some, the result is reported as dependent on the readout and H1 is not supported. For each Π1 bin we report the share of Δ coming from evaluation times where the true cell had zero occupancy, and bootstrap intervals (over landscapes) for every λ.

**14.3 Band (Claude, Gemini).** The band is defined per observation regime as one contiguous range of log Π1. Development bins are widened until each holds at least 20 runs from at least 5 landscapes before the median is taken.

## 15. v2.4 changes after round 6 (override §14 where they differ)

**15.1 Generator checks (Claude, Gemini, ChatGPT).** Run over every admissible configuration, not a sample. At M = 32: if ≤2-bit and ≤3-bit λ₂ differ by more than 10%, the ≤3-bit value is compared with ≤4-bit (41,449 states, sparse); if those also differ by more than 10%, the configuration is excluded and counted. Independently, for every admissible configuration, 1/λ₂ is compared with a trajectory estimate from the unmodified chip (no censoring, observations off): the integrated autocorrelation time of the active-cell index. If they differ by more than a factor 1.5, the configuration is flagged and H1 is also reported with the trajectory estimate as τ_mix. The ≤3-bit comparison is described as a convergence check, not proof.

**15.2 Band and λ (Claude).** The band is defined once at the primary λ = 10⁻³ and kept for λ = 10⁻² and 10⁻⁴. If several contiguous ranges qualify, the widest is taken (ties: the one with smaller Π1).

**15.3 Conjunction rule (Gemini).** H1 is supported only if the criterion of 12.5 holds at all three λ. No multiplicity correction is applied: requiring all three is intended to be conservative, and the higher chance of a false "not supported" is accepted and stated. Raw-occupancy results are read alongside (ChatGPT).

## 16. v2.5 definitions after round 7

**16.1 Active-cell index (Claude).** On the uncensored chip, the active-cell index at time t is the index of the single active bit when exactly one bit is active; at times with 0 or ≥ 2 active bits it holds its last one-hot value. The fraction of time with 0 or ≥ 2 active bits is reported per configuration.

**16.2 Deciding estimator (Claude).** H1 is decided with τ_mix = 1/λ₂ of the censored generator (≤ 2-bit, or ≤ 3-bit under 15.1) for all configurations, flagged or not. The analysis with the trajectory estimate is secondary and reported alongside; it cannot change the H1 verdict.

**16.3 Exclusions (Claude).** For each regime, the range of log Π1 covered by excluded configurations (15.1 and 11.4/13.2) is reported, so that any gap in coverage (for example at high temperature) is visible.

**16.4 Wording (ChatGPT).** If H1 fails only because the conjunction over λ fails, it is reported as "not supported", not as evidence against collapse.
