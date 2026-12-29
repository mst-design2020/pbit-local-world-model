# EX2 OSF registration — draft text (English, for the OSF form)

Values in {braces} are filled in from results/dw/ex2/frozen.json and power_summary.json after stage 1 and the power runs, before registration.

## Metadata
Title: Choosing the decision block length of a warm-started Gibbs sampler from observable cues in greedy route choice on a changing grid

Description: Third registration in this line of work, after Q1 (osf.io/4keba) and EX1 (osf.io/g4q6c). EX1 found that taking the greedy decision from one 16-sweep block of a 1024-sweep warm-started Gibbs chain reduced regret in a slowly changing world (Gw/G1024 = 0.62) and increased it in a fast one (1.18). Here the block length b (1 to 1024 sweeps) is chosen each day by a fixed rule from a cue the agent can observe. The primary question is whether the main rule (cue: rate of change of the route chosen on the 1024-sweep mean) recovers more than half of the gain that a lookup table of the best b for each known rate of change has over the best single fixed b. EX1's condition for running this follow-up (H1 and H2 both supported) was not met; this study is an exploratory follow-up based only on EX1's perturbation-size result. Full plan (Japanese), code and frozen settings: github.com/mst-design2020/pbit-local-world-model, branch claude/project-thread-gjyyf8, commit {COMMIT}.

License CC BY 4.0. Subjects: Physical Sciences and Mathematics / Computer Sciences. Tags: combinatorial semi-bandit, exploration, Gibbs sampling, Ising model, non-stationary, adaptive exploration.

## Overview
### Research questions or hypotheses
Background. In EX1 (osf.io/g4q6c) the posterior and chain were those of a 1024-sweep warm-started Gibbs sampler (WG1024), and only the estimate used for the greedy decision changed. Using one random 16-sweep block (Gw) gave Gw/G1024 = 0.620 [0.544, 0.706] at rho = 0.003 and 1.18 at rho = 0.1. Gw and an independent control with matched error size gave similar regret, so a role for dependence between edges is not claimed. On selection seeds (stage 0 of this study), the best fixed block length b rose with the rate of change rho (4, 8, 64, 512, 256, 1024 for rho = 0.001 to 0.3), and a lookup table of the best b per rho beat the best single fixed b (b* = {BSTAR}) by 14% (cross-validated).

Deviation from EX1's registration. EX1 stated that the next experiment would follow only if both its H1 and H2 were supported. H2 was inconclusive. This study is therefore an exploratory follow-up based only on EX1's perturbation-size result (H1, H1b). It makes no claim about the role of dependence. "Confirmatory" below refers only to the tests registered here.

Assumptions stated in advance.
- The prior and the world's rate of change rho are known to the predictor in every arm (as in Q1 and EX1). The lookup table uses rho directly; the rules D do not, but their cues may in effect track rho.
- The rules are fixed, hand-designed maps from a cue to b, tuned on selection seeds. We do not claim that the agent learns them.
- Every arm runs 1024 sweeps per day; a shorter b does not reduce computation, and no saving is claimed.
- One problem (8×8 node grid) only.

Arms. D_A, D_B, D_C, D_D (rules), table, bstar, G1024, Gw, BoB, defined under Research Design. Ratios below use seed means of per-day regret.

H1 (primary). r = sum over rho of log(mean D_A / mean bstar) divided by sum over rho of log(mean table / mean bstar), over the 8 evaluation rho. Tested as a difference: Delta = sum log(mean D_A / mean bstar) − 0.5 × sum log(mean table / mean bstar).
- Supported (r > 0.5) if the 97.5th percentile of the bootstrap distribution of Delta is below 0.
- Not supported if the 2.5th percentile is above 0.
- Otherwise inconclusive.
- Undetermined if the 2.5th percentile of sum log(mean bstar / mean table) is at or below 0 (the table's gain over bstar is not established).

Secondary hypotheses (one-sided bootstrap p-values, Holm over the four at 0.05):
- H2: geometric mean over the 8 rho of D_A/bstar is below 1.
- H3: slow worlds (rho at most 0.003): geometric mean of D_A/Gw is below 1.05.
- H4: fast worlds (rho at least 0.1): geometric mean of D_A/G1024 is below 1.05.
- H5: the two rho values not on the selection grid (0.002, 0.05): geometric mean of D_A/table is below 1.05. This favours D_A only to the extent that interpolating the table is imprecise; this is stated with the result.

### Foreknowledge of data
Selected: "Data does not yet exist." (evaluation seeds)

### Explanation of foreknowledge
The confirmatory data (evaluation seeds 2101 to {2100+N}) will be generated only after registration.
- Stage 0 (fixed b, seeds 2001-2048, 6 rho), stage 1 (cue standardisation, coarse and fine grids, seeds 2001-2048) and the power runs (frozen D_A, bstar and table, seeds 2049-2096, all 8 rho) have been run and inspected. They fixed b*, the table, the rules and N. They are not used for any confirmatory test.
- On the selection seeds, D_A/bstar was {SCORE_A} (geometric mean); on the power seeds r was {R_HAT} [{R_LO}, {R_HI}]. These are not confirmatory.
- The plan went through review by AI models only (two other AI systems and separate instances of the drafting model): 9 versions; all three reviewers approved version 9.
- Code frozen at commit {COMMIT}: code/dw/dw2run_fast.py (numba version of the EX1 day loop; regret and prediction scores match dw2run.py bit for bit on the runs checked), fastchain.py, ex2rule.py, gen_ex2_jobs.py, run_ex2_jobs.sh, analyze_ex2_eval.py, ex2stats.py; settings results/dw/ex2/frozen.json and power_summary.json. Environment: Python 3.13.18, NumPy 2.5.3, Numba 0.68.1.
- Identity tests (code/dw/test_ex2_identity.py; rho = 0.003 and 0.1, seed 2001, T = 1000): the rule arm with b fixed at 1024 gives the same regret, prediction scores and operation counts as G1024, and with b fixed at 16 the same as Gw (EX1 code). Result file: results/dw/ex2/identity_test.json.

## Research design
Study type: Simulation study. Causal interpretation: Indirect inference. Blinding: No blinding is involved.

### Additional blinding
Computer simulation with no human or animal subjects. Unintended influences are limited by freezing the code, the settings (frozen.json), N and the analysis script before the evaluation seeds are generated, and by running the analysis once. The analysis stops on any mismatch in seeds, rho or T, in the recorded rule settings of the rule arms and BoB, or in the recorded block length of the fixed arms.

### Study design
Simulation of a combinatorial semi-bandit on a changing grid; paired design (every arm on every seed and rho).
- World and observations as in EX1: 8×8 node grid (112 edges), Ising prior with J = 1.2, observed cost = base cost × (1 + 0.5 × congestion state) + Gaussian noise with SD 1.0, T = 1000 days, Glauber dynamics at rate rho in {0.001, 0.002, 0.003, 0.01, 0.03, 0.05, 0.1, 0.3}. 0.002 and 0.05 are not on the selection grid.
- Each day the greedy agent takes the shortest path on estimated congestion probabilities and observes only that path's edges. The posterior and chain are those of WG1024 in every arm; only the decision estimate differs: for block length b < 1024, the mean of one randomly drawn block of b consecutive sweeps of the day's chain (block drawn with RandomState([7, seed, day])); for b = 1024, the 1024-sweep mean.
Arms:
- bstar: fixed b = {BSTAR}. table: b = best b for the known rho (selection grid), with log2 b interpolated linearly in log rho and rounded for rho off the grid: {TABLE}. G1024: b = 1024. Gw: b = 16.
- D_A, D_B, D_C, D_D: log2 b_t = clip(m + s·z_t, 0, 10), rounded to an integer; b_t = b* on days 0-29; z_t = (cue_t − mu)/sd with mu, sd frozen from runs with b fixed at b*. Cues (observable quantities only):
  - A: EWMA of 1{route chosen on the 1024-sweep mean, before the decision, differs from the previous day's}.
  - B: mean days since last observation over edges not observed on the previous day.
  - C: EWMA of the predictive negative log-likelihood of the observed noisy costs.
  - D: short EWMA minus long EWMA (half-life min(10h, 300) days) of observed path cost / predicted path cost.
  - Frozen settings: {RULES}.
- BoB (descriptive only): EXP3 over the 11 values of b, one choice per 32-day block, reward = block mean of 1 − (observed cost of the chosen path / cost of the same path with every edge congested), clipped to [0, 1] (Cheung, Simchi-Levi & Zhu 2019 form). With 32 blocks and 11 choices it can learn little; it is not used in any test.
No arms will be added.

### Randomization
No assignment of subjects. Worlds, base costs, noise and sampler seeds come from fixed seeds. Block draws use a stream separate from the chain's; BoB draws use RandomState([8, seed, block]).

## Sampling
### Data collection procedures
All data are generated by simulation with the frozen code. Unit of analysis: one seed (world, base costs, noise, sampler seed), T = 1000 days, all arms at all 8 rho. Procedure: gen_ex2_jobs.py eval {N} lists the runs; run_ex2_jobs.sh runs them (possibly split across machines with the same software versions) and logs every attempt. Collection stops when all files exist.

### Sample size
N = {N} seeds (2101 to {2100+N}), all arms, 8 rho.

### Sample size rationale
N was set from the power seeds (2049-2096), where the frozen D_A, bstar and table were actually run at all 8 rho. For N = 96, 104, ..., 192, 2000 simulated experiments each drew N seeds with replacement (jointly across rho) and applied the H1 decision with a 2000-resample bootstrap; "supported" counted as success and all other outcomes, including "undetermined", as failure (seed 20261229). The smallest N with power at least 0.8 was {N80}; N = 1.25 × that, rounded up to a multiple of 8 and capped at 192. The factor 1.25 allows for the underestimate of between-seed variation from resampling 48 seeds; it carries no statistical guarantee. The point estimate of the effect on the power seeds is used, so the power is optimistic; with the effect shrunk to the lower 95% bound of r (an approximation: each seed's D_A/bstar ratio raised to the power r_lower/r_hat) it was {POWER_LO}. If no N up to 192 had reached 0.8, stage 2 would not have been run (rule fixed in advance).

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
No parametric model. Paired percentile bootstrap over seeds (seeds resampled jointly across rho and arms), 20000 resamples, seed 20261231, numpy linear quantiles. Code: code/dw/analyze_ex2_eval.py at commit {COMMIT}.

### Transformations
Logs of seed-mean ratios only.

### Inference criteria
- H1: as above (two-sided 95% interval of Delta; undetermined rule).
- H2-H5: one-sided bootstrap p = fraction of resamples at or beyond the line; Holm over the four at familywise 0.05; one-sided upper bounds reported at the Holm-adjusted level.
- Percentile intervals have approximate coverage; error rates are nominal.
Interpretation fixed in advance:
- H1 supported: the cue-based rule recovers more than half of the table's gain without using rho in the rule. Because the cue may track rho, this is read as "an observable cue can stand in for knowing rho here", not as learning.
- H1 not supported: the rule recovers less than half of the table's gain.
- H1 inconclusive: the data do not decide whether the rule recovers more than half of the table's gain.
- H1 undetermined: the table's gain over b* is not established on the evaluation seeds, so r cannot be interpreted; no judgement on H1 is made.
- If the selected sign of s is the opposite of the expected direction (A: shorter b when the route is stable), this is reported as such and no link to the brain-inspired motivation is drawn.
- If s = 0 had been selected for D_A, D_A would equal a fixed b and r would be near 0; this is reported as such.

### Data inclusion and exclusion
All seeds are used; no outlier removal; zero-regret runs are counted and reported. The analysis stops (no judgement reported until resolved) on any mismatch described under Additional blinding.

### Missing data
A seed missing any arm at any rho is dropped from all judgements and reported. Interrupted runs are re-run with the same seed, at most twice.

### Other planned analysis
Descriptive, in analyze_ex2_eval.py: D_B, D_C, D_D and BoB ratios; distribution of b chosen by each rule per rho and its mean absolute log2 distance from the table; contribution of each rho to r; the table's gain over bstar with interval. Descriptive, in a separate script after the judgements: shift of the cue distribution under D relative to b* (used for standardisation) and time series of b and cue (oscillation check).

## Other
Independent author (no affiliation). Third registration in this line (Q1 osf.io/4keba, EX1 osf.io/g4q6c).
Prior work: value-difference-based adaptive exploration (Tokic 2010); change-detection and adaptive-exploration non-stationary bandits, including combinatorial versions; Bandit-over-Bandits (Cheung, Simchi-Levi & Zhu 2019); adaptive learning rates for follow-the-perturbed-leader; approximate-inference Thompson sampling (Mazumdar et al. 2020); predictive sampling (Liu, Van Roy & Xu 2023). Brain research used only as motivation: decisions from few samples (Vul et al. 2014), computational noise as a source of exploration (Findling et al. 2019), and switching of exploration with performance (Aston-Jones & Cohen 2005). The new element is setting the sampler's own Monte Carlo noise (through the decision block length) from an observable cue.
Motivation: probabilistic-bit (p-bit) hardware performs Gibbs sampling quickly; this asks whether the amount of the sampler's own noise used for a decision can be set from the agent's state. Software simulation only; no hardware claim.
Full plan (Japanese): plans/dw/PLAN_EX2_v9.md; review log: plans/dw/点検記録_EX2_1229.md.
