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

## Step 0 results and choices (2026-12-28 06:40 JST, before any 8x8 HY run)
- Law-level 3x3 (results/dw/hy0, 2 J × 5 ρ × 4 instances, T=300): all anchored mechanisms pass the no-evidence drift test (0.000); unanchored SA drifts by 0.055 and SA-mf by 0.171 (as the review predicted). TV vs exact (J=1.2, ρ=0.003/0.01/0.03/0.1/0.3): REF 0.082/0.159/0.161/0.169/0.166; SAa 0.065/0.115/0.128/0.136/0.132; LR (linear response) 0.063/0.098/0.103/0.111/0.094; PROJa 0.066/0.102/0.113/0.099/0.079; SIM 0.065/0.100/0.107/0.092/0.068.
- Rule deviation, stated openly: the plan said "lowest TV goes to step 1". SIM and PROJa need the exact belief law or covariance, which exists only by enumeration; their chain versions would add sampling noise not measured here. LR is the best mechanism that needs only marginals, so LR is taken to step 1; the cheap arm is LR with the mean-field closure (LRmf), not SA-mf-anchored, so that both arms share one mechanism.
- Chain-level 3x3 (results/dw/hy0b, 16 sweeps): with posterior marginals from the pre-evidence RB marginals updated on the observed edges (no extra sweeps), marginal error vs exact is 15–25% lower than WG16 (REF) at every ρ for both LR and LRmf; using 2 extra post-evidence sweeps instead is worse (noise). Chosen: HY16 = LR with diagonal-updated posterior marginals; HYmf16 = LRmf, same.
- Cost (8x8): HY16 ≈ 29× WG16's counted operations (the exact closure), HYmf16 ≈ 1.9×. Cost-matched WG arms: WGm464 (for HY16) and WGm32 (for HYmf16).
- Selection instances 1001–1008, evaluation 1101–(1100+N), 16x16 replication 1201–.

## Selection half (8 instances, 1001–1008), frozen before evaluation (2026-12-28 06:50 JST)
- Descriptive only (n=8). TS: HY16/FF 1.07, HY16/WG16 at fast ρ 1.05, HYmf16/FF 0.93, HYmf16/WGm32 0.86, HYmf16/WG16 at fast ρ 0.88. Greedy: HY16/FF 0.84, HYmf16/FF 0.82 (wide intervals).
- Warning seen before evaluation: on 8×8 the hybrid's Brier score is worse than WG16's at ρ ≥ 0.03 (e.g. ρ=0.1 TS: HY16 0.178, HYmf16 0.176, WG16 0.138, WGm464 0.117). The 3×3 accuracy gain did not carry over. Where HYmf16 lowers TS regret, it does so with worse calibration, so a regret gain would not by itself show better prediction.
- FF-cal is not stronger than FF here (TS ratio WG16/FF-cal 1.08 vs WG16/FF 1.07).
- No rule or method is changed. Evaluation: instances 1101–1196 (N = 96, the cap), all methods except FF-mf-cal, same analysis as above (ratio of instance means, bootstrap), Holm as written in step 1.
