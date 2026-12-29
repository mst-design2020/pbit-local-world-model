# EX2 OSF registration — text as entered (plan v10.3, frozen commit 36f746a86)

Placeholders filled from results/dw/ex2/frozen.json, power_summary.json and power_summary_v10.json at commit 36f746a86.

## Metadata
Title: Choosing the decision block length of a warm-started Gibbs sampler from observable cues in greedy route choice on a changing grid

Description: Third registration in this line of work, after Q1 (osf.io/4keba) and EX1 (osf.io/g4q6c). EX1 found that taking the greedy decision from one 16-sweep block of a 1024-sweep warm-started Gibbs chain reduced regret in a slowly changing world (Gw/G1024 = 0.62) and increased it in a fast one (1.18). Here the block length b (1 to 1024 sweeps) is chosen each day by a fixed rule from a cue the agent can observe. The primary question is whether the main rule (cue: rate of change of the route chosen on the 1024-sweep mean) has lower regret than the best-performing single fixed b selected on the selection seeds, as a geometric mean over 8 rates of change. The primary hypothesis was changed after the power-seed results became available, while the evaluation seeds remained unused; the change, its reason and the earlier question are stated under Hypotheses, and the earlier question is still reported. EX1's condition for running this follow-up (H1 and H2 both supported) was not met; this study is an exploratory follow-up based only on EX1's perturbation-size result. Full plan (Japanese), code and frozen settings: github.com/mst-design2020/pbit-local-world-model, branch claude/project-thread-gjyyf8, commit 36f746a86.

License CC BY 4.0. Subjects: Physical Sciences and Mathematics / Computer Sciences. Tags: combinatorial semi-bandit, exploration, Gibbs sampling, Ising model, non-stationary, adaptive exploration.

## Overview
### Research questions or hypotheses
Background. In EX1 (osf.io/g4q6c) the posterior and chain were those of a 1024-sweep warm-started Gibbs sampler (WG1024), and only the estimate used for the greedy decision changed. Using one random 16-sweep block (Gw) gave Gw/G1024 = 0.620 [0.544, 0.706] at rho = 0.003 and 1.18 at rho = 0.1. Gw and an independent control with matched error size gave similar regret, so a role for dependence between edges is not claimed. On selection seeds (stage 0 of this study), the best fixed block length b broadly rose with the rate of change rho (4, 8, 64, 512, 256, 1024 for rho = 0.001 to 0.3), and a lookup table of the best b per rho beat the best single fixed b (b* = 64) by 14% (cross-validated).

Deviation from EX1's registration. EX1 stated that the next experiment would follow only if both its H1 and H2 were supported. H2 was inconclusive. This study is therefore an exploratory follow-up based only on EX1's perturbation-size result (H1, H1b). It makes no claim about the role of dependence. "Confirmatory" below refers only to the tests registered here: the evaluation analysis is prospectively specified and uses untouched evaluation seeds. However, the primary hypothesis was selected after inspection of the power-seed results, as disclosed below.

Assumptions stated in advance.
- The prior and the world's rate of change rho are known to the predictor in every arm (as in Q1 and EX1). The lookup table uses rho directly; the rules D do not, but their cues may in effect track rho.
- The rules are fixed, hand-designed maps from a cue to b, tuned on selection seeds. We do not claim that the agent learns them.
- Every arm runs 1024 sweeps per day; a shorter b does not reduce computation, and no saving is claimed.
- One problem (8×8 node grid) only.

Change of the primary hypothesis before any evaluation data were generated (deviation from the internal plan, stated in full).
- The internal plan version 9 (commit 2d02eb9, approved by all reviewers) had as primary hypothesis "the rule recovers more than half of the table's gain over bstar" (r above 0.5, tested through Delta, defined below) and, as secondary H2, "the geometric mean of D_A/bstar is below 1". That plan was not registered.
- Its power analysis on the power seeds (2049-2096) gave r = 0.506 [0.188, 0.831], right on the line, and a power of 2-4% for every N from 96 to 192. By the rule of that plan the evaluation was not run.
- After seeing these power-seed results, including G = geometric mean of D_A/bstar = 0.924 [0.877, 0.970] and its value at each rho, we promoted the version-9 secondary H2 to primary (plan version 10). The estimator is unchanged; the decision now uses the two-sided 95% interval instead of the Holm-adjusted one-sided bound of version 9. The number of secondary tests under Holm falls from four to three because H2 became primary. The power seeds are not used for any judgement. Although H2 was specified in version 9, its promotion to primary was informed by the observed power-seed results, and this removes it from the Holm family of version 9. The primary test should therefore not be read as an entirely independent, prospectively selected confirmatory test, and its nominal 5% error rate does not cover this choice.
- The evaluation seeds (2101 onward) have never been run. The frozen rules and settings are unchanged.
- The version-9 primary (r and Delta, with its decision rule) is computed on the evaluation seeds by the same script and reported whatever the result.

Arms. D_A, D_B, D_C, D_D (rules), table, bstar, G1024, Gw, BoB, defined under Research Design. Ratios below use seed means of per-day regret.

H1 (primary). G = geometric mean over the 8 evaluation rho of (mean D_A / mean bstar).
- Supported (D_A has lower regret than bstar) if the 97.5th percentile of the bootstrap distribution of G is below 1.
- Not supported (D_A has higher regret) if the 2.5th percentile is above 1.
- Otherwise inconclusive.
- Reported but not a test: whether the 97.5th percentile is below 0.95. A reduction of at least 5% relative to bstar (5% as an ordinary percentage of 1, as elsewhere in the plan) is considered practically meaningful for interpretation. The primary superiority test, however, is against a ratio of 1, not 0.95; a reduction of 5% or more is claimed only if the 97.5th percentile is below 0.95.

Secondary hypotheses (one-sided percentile-bootstrap tail probabilities, Holm-style step-down over the three at nominal familywise 0.05; details under Inference criteria):
- H3: slow worlds (rho at most 0.003): geometric mean of D_A/Gw is below 1.05.
- H4: fast worlds (rho at least 0.1): geometric mean of D_A/G1024 is below 1.05.
- H5: the two rho values not on the selection grid (0.002, 0.05): geometric mean of D_A/table is below 1.05. This favours D_A only to the extent that interpolating the table is imprecise; this is stated with the result.
The power of the secondary tests was not assessed. On the power seeds, D_A/table was 1.04 and 1.02 at the two H5 rho values, close to the margin.

Reported descriptively (version-9 primary). r = sum over rho of log(mean D_A / mean bstar) divided by sum over rho of log(mean table / mean bstar). Delta = sum log(mean D_A / mean bstar) − 0.5 × sum log(mean table / mean bstar), with the version-9 rule: r above 0.5 if the 97.5th percentile of Delta is below 0, r below 0.5 if the 2.5th percentile is above 0, otherwise inconclusive, and undetermined if the 2.5th percentile of sum log(mean bstar / mean table) is at or below 0.

### Foreknowledge of data
Selected: "Data does not yet exist." (evaluation seeds)

### Explanation of foreknowledge
The evaluation data (seeds 2101 to 2292) will be generated only after registration.
- Stage 0 (fixed b, seeds 2001-2048, 6 rho), stage 1 (cue standardisation, coarse and fine grids, seeds 2001-2048) and the power runs (frozen D_A, bstar and table, seeds 2049-2096, all 8 rho) have been run and inspected. They fixed b*, the table, the rules and N. They are not used for any confirmatory test.
- On the selection seeds, D_A/bstar was 0.914 (geometric mean). On the power seeds, G was 0.924 [0.877, 0.970] and r was 0.506 [0.188, 0.831]; per rho, D_A/bstar was below 1 mainly in slow worlds (0.77-0.89 for rho 0.001-0.003) and about 1.04 at rho 0.01 and 0.03. These are not confirmatory.
- The plan went through review by AI models only (two other AI systems and separate instances of the drafting model): 9 versions, all three reviewers approving version 9; then version 10 (change of primary, above), reviewed again by all three reviewers through versions 10.0 to 10.3, all three approving version 10.3. AI review is not a substitute for review by domain experts.
- Code frozen at commit 36f746a86: code/dw/dw2run_fast.py (numba version of the EX1 day loop; regret and prediction scores match dw2run.py bit for bit on the runs checked), fastchain.py, ex2rule.py, gen_ex2_jobs.py, run_ex2_jobs.sh, analyze_ex2_eval.py, ex2stats.py; power_ex2_v10.py; settings results/dw/ex2/frozen.json and power_summary_v10.json. Environment: Python 3.13.18, NumPy 2.5.3, Numba 0.68.1.
- Identity tests (code/dw/test_ex2_identity.py; rho = 0.003 and 0.1, seed 2001, T = 1000): the rule arm with b fixed at 1024 gives the same regret, prediction scores and operation counts as G1024, and with b fixed at 16 the same as Gw (EX1 code). Result file: results/dw/ex2/identity_test.json.

## Research design
Study type: Simulation study. Causal interpretation: Indirect inference. Blinding: No blinding is involved.

### Additional blinding
Computer simulation with no human or animal subjects. Unintended influences are limited by freezing the code, the settings (frozen.json), N and the analysis script before the evaluation seeds are generated, and by running the analysis once. The analysis stops on any mismatch in seeds, rho or T, in the recorded rule settings of the rule arms and BoB, or in the recorded block length of the fixed arms.

### Study design
Simulation of a combinatorial semi-bandit on a changing grid; paired design (every arm on every seed and rho).
- World and observations as in EX1: 8×8 node grid (112 edges), Ising prior with J = 1.2, observed cost = base cost × (1 + 0.5 × congestion state) + Gaussian noise with SD 1.0, T = 1000 days, Glauber dynamics at rate rho in {0.001, 0.002, 0.003, 0.01, 0.03, 0.05, 0.1, 0.3}. 0.002 and 0.05 are not on the selection grid.
- Each day the greedy agent takes the shortest path on estimated congestion probabilities and observes only that path's edges. The posterior and chain are those of WG1024 in every arm; only the decision estimate differs: for block length b below 1024, the mean of one randomly drawn block of b consecutive sweeps of the day's chain (block drawn with RandomState([7, seed, day])); for b = 1024, the 1024-sweep mean.
Arms:
- bstar: fixed b = 64. table: b = best b for the known rho (selection grid), with log2 b interpolated linearly in log rho and rounded for rho off the grid: b = 4, 8, 8, 64, 512, 512, 256, 1024 for rho = 0.001, 0.002, 0.003, 0.01, 0.03, 0.05, 0.1, 0.3. G1024: b = 1024. Gw: b = 16.
- D_A, D_B, D_C, D_D: log2 b_t = clip(m + s·z_t, 0, 10), rounded to an integer; b_t = b* on days 0-29; z_t = (cue_t − mu)/sd with mu, sd frozen from runs with b fixed at b*. Cues (observable quantities only):
  - A: EWMA of 1{route chosen on the 1024-sweep mean, before the decision, differs from the previous day's}.
  - B: mean days since last observation over edges not observed on the previous day.
  - C: EWMA of the predictive negative log-likelihood of the observed noisy costs.
  - D: short EWMA minus long EWMA (half-life min(10h, 300) days) of observed path cost / predicted path cost.
  - Frozen settings: D_A (cue A, half-life h = 100 days, m = 5.5, s = 2.5, mu = 0.11513, sd = 0.12131); D_B (cue B, h = 10, m = 4.0, s = −1.0, mu = 384.54, sd = 214.10); D_C (cue C, h = 100, m = 4.5, s = 2.5, mu = 1.41772, sd = 0.018114); D_D (cue D, h = 100, m = 4.0, s = 2.0, mu = −0.000278, sd = 0.007773); h is not used by cue B; full-precision values in frozen.json.
- BoB (descriptive only): EXP3 over the 11 values of b, one choice per 32-day block, reward = block mean of 1 − (observed cost of the chosen path / cost of the same path with every edge congested), clipped to [0, 1] (Cheung, Simchi-Levi & Zhu 2019 form). With 32 blocks and 11 choices it can learn little; it is not used in any test.
No arms will be added.

### Randomization
No assignment of subjects. Worlds, base costs, noise and sampler seeds come from fixed seeds. Block draws use a stream separate from the chain's; BoB draws use RandomState([8, seed, block]).

## Sampling
### Data collection procedures
All data are generated by simulation with the frozen code. Unit of analysis: one seed (world, base costs, noise, sampler seed), T = 1000 days, all arms at all 8 rho. Procedure: gen_ex2_jobs.py eval 192 lists the runs; run_ex2_jobs.sh runs them (possibly split across machines with the same software versions) and logs every attempt. Collection stops when all files exist.

### Sample size
N = 192 seeds (2101 to 2292), all arms, 8 rho.

### Sample size rationale
N was set from the power seeds (2049-2096), where the frozen D_A, bstar and table were actually run at all 8 rho (code/dw/power_ex2_v10.py, seed 20261230). For each N on the grid 96, 104, ..., 192, 2000 simulated experiments each drew N seeds with replacement (jointly across rho) and applied the H1 decision with a 2000-resample bootstrap; only "supported" counted as success.
- At the point estimate of the effect, power was 0.998 already at N = 96, so the evaluation is run. If no N up to 192 had reached 0.8 at the point estimate, the evaluation would not have been run.
- Because the point estimate is optimistic, N was set with the effect shrunk to the upper end of its 95% interval on the power seeds (G = 0.970; D_A multiplied by 0.970/0.924, which preserves the relative spread between seeds): the smallest grid N with power at least 0.8, or 192 (the cap of the internal plan) if none reached it. No grid N reached 0.8 under the shrunk effect, so N = 192, the cap; power under the shrunk effect at N = 192 was 0.60. The design therefore does not reach 80% power if the true effect is as small as G = 0.970; N = 192 is the largest N the internal plan allowed, and an inconclusive result will be reported as such.
- History of this rule: the first version-10 rule (1.25 × the smallest N reaching 0.8 at the point estimate) gave N = 120. When power at N = 120 under the shrunk effect turned out to be 0.42, the rule was changed, on a reviewer's advice, to the one above. This change only increased N.
- Resampling 48 seeds may underestimate between-seed variation; these power values carry no statistical guarantee.

### Starting and stopping rules
Collection starts after registration and ends when all N × 8 × 9 files are complete. No interim analysis, no optional stopping. Interrupted runs are re-run with the same seed, at most twice, and logged. The analysis is run once.

## Variables
### Manipulated variables
1. Arm (decision block length rule): D_A, D_B, D_C, D_D, table, bstar, G1024, Gw, BoB.
2. Rate of change rho (8 values).

### Measured variables
Primary: Rmean, mean per-day regret over 1000 days (true expected cost of the chosen path minus that of the day's shortest path).
Descriptive: daily b chosen by D and BoB; cue values; route switch rate; distinct edges observed; predictive log loss and Brier score.

### Indices
Seed-mean ratios and the sums of log seed-mean ratios over rho defined above (r, Delta, geometric means). Per-seed log ratios are not used.

## Analysis plan
### Statistical models
No parametric model. Paired percentile bootstrap over seeds (seeds resampled jointly across rho and arms), 20000 resamples, seed 20261231. Linear quantiles (numpy default) are used for H1 and the descriptive version-9 analysis; the secondary one-sided upper bounds use numpy's "higher" quantile method. Code: code/dw/analyze_ex2_eval.py at commit 36f746a86.

### Transformations
Logs of seed-mean ratios only.

### Inference criteria
- H1: as above (two-sided 95% interval of G).
- H3-H5: one-sided percentile-bootstrap tail probabilities, with a Holm-style step-down adjustment across the three tests at a nominal familywise level of 0.05. The tail probability is the fraction of bootstrap replicates at or beyond the margin of 1.05. It is below a level alpha exactly when the one-sided (1 − alpha) percentile upper bound, computed with numpy's "higher" quantile method, is below 1.05, so the procedure compares these upper bounds with 1.05 at the Holm-adjusted levels (0.05/3, 0.05/2, 0.05), stopping at the first failure. Because these are percentile-bootstrap procedures, the resulting error rates are approximate rather than guaranteed finite-sample levels. The adjusted upper bounds are reported.
- Version-9 primary: as above, descriptive.
- Percentile intervals have approximate coverage; error rates are nominal.
Interpretation fixed in advance:
- H1 supported: on this grid of 8 rates of change, the cue-based rule has lower regret than the selected best-performing single fixed b, as a geometric mean. It does not mean that the rule is better at every rho; per-rho ratios and absolute differences are reported with it. Because the cue may track rho, this is read as "an observable cue can stand in for part of knowing rho here", not as learning. The geometric mean depends on the choice of rho grid (three of the eight values are slow worlds).
- H1 not supported: the rule has higher regret than the selected best fixed b.
- H1 inconclusive: the data do not decide whether the rule has lower or higher regret than the selected best fixed b.
- Whatever the result, the rule is compared descriptively with the table (which uses rho): on the power seeds it was about 8% worse than the table.
- If the selected sign of s is the opposite of the expected direction (A: shorter b when the route is stable), this is reported as such and no link to the brain-inspired motivation is drawn.
- The selected s for D_A (2.5) lies at the edge of the fine grid, and one coarse candidate (h 30, m 6, s 2) scored within 2% of the selected rule without being refined. A better-performing rule may exist outside the searched range; the direction and size of any resulting selection bias are unknown. A wider search after the evaluation would be exploratory.

### Data inclusion and exclusion
All complete seeds are used; no outlier removal is performed; zero-regret runs are counted and reported (ratios are taken between seed means, so they remain defined). The analysis stops (no judgement reported until resolved) on any mismatch described under Additional blinding.

### Missing data
A seed missing any arm at any rho is dropped from all judgements and reported. Interrupted runs are re-run with the same seed, at most twice.

### Other planned analysis
Descriptive, in analyze_ex2_eval.py: D_B, D_C, D_D and BoB ratios; distribution of b chosen by each rule per rho and its mean absolute log2 distance from the table; per-rho D_A/bstar and absolute differences; contribution of each rho to r; the table's gain over bstar with interval. Descriptive, in a separate script after the judgements: shift of the cue distribution under D relative to b* (used for standardisation) and time series of b and cue (oscillation check).

## Other
Independent author (no affiliation). Third registration in this line (Q1 osf.io/4keba, EX1 osf.io/g4q6c).
Prior work: value-difference-based adaptive exploration (Tokic 2010); change-detection and adaptive-exploration non-stationary bandits, including combinatorial versions; Bandit-over-Bandits (Cheung, Simchi-Levi & Zhu 2019); adaptive learning rates for follow-the-perturbed-leader; approximate-inference Thompson sampling (Mazumdar et al. 2020); predictive sampling (Liu, Van Roy & Xu 2023). Brain research used only as motivation: decisions from few samples (Vul et al. 2014), computational noise as a source of exploration (Findling et al. 2019), and switching of exploration with performance (Aston-Jones & Cohen 2005). The new element is setting the sampler's own Monte Carlo noise (through the decision block length) from an observable cue.
Motivation: probabilistic-bit (p-bit) hardware performs Gibbs sampling quickly; this asks whether the amount of the sampler's own noise used for a decision can be set from the agent's state. Software simulation only; no hardware claim.
Full plan (Japanese): plans/dw/PLAN_EX2_v9.md and the changes in plans/dw/PLAN_EX2_v10.md; review log: plans/dw/点検記録_EX2_1229.md.
