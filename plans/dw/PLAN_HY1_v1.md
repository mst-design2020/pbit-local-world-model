# HY1 plan v1 (2026-12-28): factored prediction re-embedded into a correlated Ising belief

Motivation (stage 2): the correlated warm-started Gibbs belief (WG16) lowers greedy-routing regret vs the factored filter (FF) at slow change; the advantage shrinks or reverses at fast change. Hypothesis (not yet isolated): the independent-refresh prediction step is the weak part. Reviews (相談結果_ハイブリッド_1228.md): correlated joint sampling does not help TS (WGind16 better); the benefit is in the correlated update. FF itself drifts away from the prior without data (stationary mean 0.10 on 8x8, 0.22 on 16x16 vs 0.30).
Prior work: Boyen and Koller 1998; factored frontier (Murphy and Weiss 2001); factored particles (Ng, Peshkin and Pfeffer 2002); decayed MCMC filtering (Marthi et al. 2002); Choi, Wang and Wolfer.

## Step 0 (3x3, exact filter available): choose the prediction mechanism
Candidates, each followed by the same correlated update and 16 warm sweeps:
- SA-anchored: D += [logit f(m) − logit m] − [logit f(q) − logit q], f = one-day FF prediction, m = chain marginals after the day's evidence (a few sweeps after the update).
- SA-mf-anchored: same with the mean-field prediction (cost close to WG16).
- PROJ: moment matching of the fixed-J Ising belief to f(m) by Newton steps (exact on 3x3; chain-estimated covariance on larger grids).
- SIM: apply one day of the true dynamics (Poisson(ρE) heat-bath refreshes) to the chain's current state, then refit the field to the resulting chain marginals (no factored step).
Measures vs the exact predictive: TV, marginal and pair errors, Brier; no-evidence drift test (with no observations the belief must stay at the prior). The mechanism with the lowest TV that passes the drift test goes to step 1, plus SA-mf-anchored as the cheap arm. Chosen before any 8x8 run.

## Step 1 (8x8 primary, 16x16 replication)
- Methods: HY16 (chosen mechanism), HYmf16 (cheap), HYind16 (HY marginals, independent sampling; TS only), WG16, WG-γ16, WG16-matched (WG with sweeps raised to HY16's counted operations), FF, FF-mf. TS and greedy.
- New instances; selection half 8, evaluation half N from the selection SD (cap 96); same ρ grid, J=1.2, mid SNR, T=1000; common random numbers and shared world.
- Metric for both rules: geometric mean over primary ρ of the ratio of instance means, paired bootstrap (primary); per-instance log ratio reported. Each ρ reported separately.
- H1 (co-primary, Holm over TS and greedy): HY16 vs FF, upper bound < 1.
- Secondary family (Holm over four): H2a HY16 vs WG16 at ρ ∈ {0.03, 0.1}, upper bound < 1; H2b HY16 vs WG-γ16 at the same ρ, upper bound < 1; H3 HY16 vs WG16 at ρ ∈ {0.003, 0.01}, upper bound < 1.05; H4 HY16 vs WG16-matched over primary ρ, upper bound < 1.
- HYmf16 gets the same H1 test (confirmatory, separate family) since it is the cost-realistic version.
- Diagnostics: Brier and calibration on unobserved edges, drift without evidence, replay error against the particle-filter reference (more histories than stage 2), counted operations and wall-clock.
- Any tuning (number of Newton steps, sweeps after the update) fixed on step 0 or the selection half only, conservatively.
- Not included: IMM switching, adaptive J.

## Caveat added to stage 2
FF drifts from the prior without data; stage 2 compared against this published form as implemented. A calibrated FF (fields chosen so that FF's own stationary point equals q) is a stronger comparator; it is added to step 1 as FF-cal (descriptive).
