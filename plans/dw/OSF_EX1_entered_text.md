# EX1 OSF registration — text as entered in the OSF form (before Register)

## Metadata
Title: Finite-sample Monte Carlo error of a warm-started Gibbs estimate of an Ising posterior as implicit exploration in greedy route choice on a changing grid

Description: Follow-up to our registration Q1 (osf.io/4keba). In Q1, raising the sweeps per decision of a warm-started Gibbs sampler for an Ising posterior from k = 16 to k = 1024 improved next-day predictive log loss by about 11%, but greedy regret got worse (G1024/G16 = 1.63 at rho = 0.003, 0.83 at rho = 0.1). We test whether the Monte Carlo error left in the 16-sweep Rao-Blackwellized mean acts as implicit exploration, similar to follow-the-perturbed-leader. The posterior and chain are those of the 1024-sweep sampler; only the estimate used for the greedy decision changes. Gw uses one random 16-sweep block of the day's chain for all edges. Gs draws a block independently per edge, removing the dependence between edges. Primary: Gw/G1024 at rho = 0.003 against 0.80. Full plan (Japanese) and frozen code: github.com/mst-design2020/pbit-local-world-model, branch claude/project-thread-gjyyf8, commit c6abcff8364b04773ab681cc0cb6dde1f0729854.

License CC BY 4.0. Subjects: Physical Sciences and Mathematics / Computer Sciences. Tags: combinatorial semi-bandit, exploration, Gibbs sampling, Ising model, non-stationary, p-bit.

## Overview
### Research questions or hypotheses
Background. This follows our registration Q1 (osf.io/4keba). In Q1, raising the sweeps per decision from k = 16 to k = 1024 improved next-day predictive log loss by about 11%, but greedy regret got worse: G1024/G16 was 1.63 at rho = 0.003 and 0.83 at rho = 0.1. At k = 1024 the greedy policy also switched routes less often and observed fewer distinct edges. Hypothesis H: the Monte Carlo error left in the k = 16 Rao-Blackwellized mean perturbs the greedy decision each day and acts as implicit exploration, similar to follow-the-perturbed-leader. The model and the fields of the posterior are the same for all k; only the number of sweeps differs.

All ratios below are instance-mean greedy regret, arm / reference. Arms are defined under Research Design.

H1 (primary), rho = 0.003, Gw/G1024.
- Supported if the 97.5th percentile of the bootstrap distribution is below 0.80.
- Refuted if the 2.5th percentile is above 0.80.
- Otherwise inconclusive.
- The line 0.80 is the rounded geometric midpoint of Q1's G16/G1024 = 0.61 and 1, so support means that at least about 45% of the Q1 gap (log scale) is reproduced.

H1b (secondary), rho = 0.1, Gw/G1024 > 1.
- Supported if the 1.25th percentile is above 1.
- Refuted if the 98.75th percentile is below 1.

H2 (secondary), rho = 0.003, Gw/Gs < 0.95.
- Supported if the 98.75th percentile is below 0.95.
- Refuted if the 1.25th percentile is above 0.95.
- Support means only that the dependence-preserving construction beats the dependence-removed one by more than 5%. It does not mean a causal effect of correlation alone.

H1b and H2 use Bonferroni over the two secondary hypotheses, with two-sided 97.5% intervals. The nominal error rates are 5% for H1, 5% for the secondary family and at most 10% overall. Percentile intervals have only approximate coverage, so these rates are nominal.

### Foreknowledge of data
Selected: "Data does not yet exist."

### Explanation of foreknowledge
The data used for the confirmatory analysis (evaluation set, instances 1801-1992) will be generated only after this plan is registered.
- Earlier pilots (one instance, 60 days) and a selection set (instances 1701-1716, rho 0.003 and 0.1) have been run and inspected. The selection set was used only to fix c for Gc and epsilon for Ge, and to report the expected power. It is not used for any confirmatory test, and N was fixed in advance rather than derived from it.
- In the selection set, Gw/G1024 at rho = 0.003 was 0.63, but this set is small and not confirmatory.
- The plan went through seven rounds of review (review by AI models only: two other AI systems and a separate instance of the drafting model). The design has been unchanged since version 3.
- Code frozen at https://github.com/mst-design2020/pbit-local-world-model, branch claude/project-thread-gjyyf8, commit c6abcff8364b04773ab681cc0cb6dde1f0729854. Files: code/dw/dw2run.py, choose_ex1.py, run_ex1_eval.sh, analyze_ex1.py, results/dw/ex1/eval_cfg.json. Environment: Python 3.13.18, NumPy 2.5.3.
- Some selection-set files were made before two record-only fields were added to the code. We re-ran three of them with the frozen code and they matched exactly. The others rely on seed determinism.
- The analysis script stops on any mismatch in file names, settings or seeds, which guards against selecting among evaluation results after the fact.

## Research design
Study type: Simulation study. Causal interpretation: Indirect inference. Blinding: No blinding is involved.

### Additional blinding
This is a computer simulation with no human or animal subjects. Blinding of treatments does not apply. Unintended influences are limited as follows: the code, the fixed parameters (c and epsilon in results/dw/ex1/eval_cfg.json) and the analysis script are frozen at commit c6abcff8364b04773ab681cc0cb6dde1f0729854 before the evaluation set is generated; the evaluation seeds (1801-1992) and N are fixed in advance; the analysis is run once; and the analysis script stops on any mismatch in file names, rho, T, recorded settings or seeds, which guards against selecting among results after the fact.

### Study design
Simulation of a combinatorial semi-bandit on a changing grid. Within-instance (paired) design: every arm is run on every instance with common random numbers.
- Grid: 8×8 node grid (112 edges), Ising prior over edge congestion states with J = 1.2, observation model: observed cost = base cost × (1 + 0.5 × congestion state in {0, 1}) + Gaussian noise with SD 1.0 (the medium signal-to-noise setting of our earlier studies), T = 1000 days, world changes by Glauber dynamics at rate rho in {0.003, 0.1}.
- Each day the agent chooses a shortest path from estimated congestion probabilities and observes only edges on the path. Each instance has its own world, base edge costs, observation noise and sampler seed.
- Posterior estimate: warm-started Gibbs sampler (WG-k = k sweeps per day, Rao-Blackwellized mean).
Main arms:
- G16: WG16, greedy.
- G16d: same decisions as G16, plus a 1024-sweep shadow chain used only for error diagnostics.
- G1024: WG1024, greedy.
- Gw: posterior and chain of WG1024; the greedy decision uses one randomly drawn 16-sweep block of the day's chain, the same block for all edges.
- Gs: as Gw, but a block is drawn independently for each edge. This keeps each edge's error on the same chain but removes the dependence between edges. It is an artificial control. Because arms observe different edges, their posteriors diverge, so realised error sizes may differ.
- Gl: the last 16-sweep block of the day's chain (descriptive).
- T16 and T1024: Thompson sampling (descriptive).
Auxiliary arm Gc: the 1024-sweep mean plus c times Gs's deviation from it, clipped to [0, 1]. c was chosen on the selection set so that the rate of days on which the chosen path differs from the path chosen with the 1024-sweep mean matches Gw's (grid c in {0.25, 0.5, 0.75, 1, 1.25, 1.5, 2}, piecewise-linear interpolation, no extrapolation). Fixed values: c = 1.3457 at rho = 0.003 and 1.0615 at rho = 0.1. Gw/Gc is not interpreted if Gc's rate falls outside +/-20% of Gw's.
Descriptive arm Ge: random-cost path mixture. With probability epsilon the path uses costs whose congestion probabilities are replaced by uniform random numbers. epsilon equals Gw's path-difference rate on the selection set: 0.052 at rho = 0.003 and 0.3449 at rho = 0.1. Ge's realised rate is expected to be smaller than epsilon.
Block draws use a random stream separate from the chain's (RandomState([7, instance, day])), so the chain is identical across Gw, Gs and Gc for the same observations. No arms will be added.
Full plan (Japanese): plans/dw/PLAN_EX1_v7.md in the repository above.

### Randomization
No assignment of subjects to conditions: all arms run on every instance. Instances are generated from fixed seeds 1801-1992. The random 16-sweep block used by Gw, Gs and Gc is drawn from a separate stream, RandomState([7, instance, day]), independent of the chain's random numbers.

## Sampling
### Data collection procedures
All data are generated by simulation with the frozen code (commit c6abcff8364b04773ab681cc0cb6dde1f0729854). No human or animal subjects are involved.
- Unit of analysis: one simulated instance (one world, base edge costs, observation noise and sampler seed), run for T = 1000 days.
- Evaluation set: instances with seeds 1801-1992, each run at rho = 0.003 and rho = 0.1 with all arms.
- Procedure: code/dw/run_ex1_eval.sh writes three files per instance and rho (main arms, Gc, Ge) to results/dw/ex1/eval, reads c and epsilon from results/dw/ex1/eval_cfg.json, and logs every attempt to eval/attempts.log.
- Selection set (seeds 1701-1716) is separate and is not part of the evaluation data.
- Duration depends on the hardware and does not affect any decision; collection stops only when all files are complete.

### Sample size
N = 192 instances (seeds 1801-1992), the same for all arms, at each of rho = 0.003 and rho = 0.1. All comparisons are paired within instance.

### Sample size rationale
N was fixed in advance. Planning value: we use Q1's bootstrap SD of the log ratio (SD 0.73, i.e. bootstrap SE of the log ratio × √N) as a proxy. This is an approximation and does not guarantee power.
- With SD 0.73, N = (2.80 × SD / ln(0.80/r))^2 gives 80% power for support of H1 when the true ratio r is at most 0.69.
- With the selection-set SD of 0.87, the threshold becomes a true ratio of at most 0.67.
- Refutation has the same power only when the true ratio is at least about 0.93, so results between these values are likely to be inconclusive.
- H2 is expected to be under-powered.

### Starting and stopping rules
Pilot testing ended with the selection set (seeds 1701-1716), which was used only to fix c and epsilon. Data collection for the evaluation set starts after this plan is registered and ends when all 192 instances × 2 values of rho × 3 files are complete. There is no interim analysis and no optional stopping. Interrupted runs are re-run with the same seed, at most twice, and logged. The analysis (code/dw/analyze_ex1.py) is run once after collection is complete.

## Variables
### Manipulated variables
Manipulated variables (all within instance, no random assignment):
1. Decision estimate / policy arm: G16, G16d, G1024, Gw, Gs, Gl, Gc, Ge, T16, T1024 (definitions under Research Design). The confirmatory contrasts are Gw vs G1024 (H1, H1b) and Gw vs Gs (H2).
2. Rate of change of the world: rho in {0.003, 0.1}.
Fixed parameters for the auxiliary arms: c = 1.3457 (rho 0.003) and 1.0615 (rho 0.1) for Gc; epsilon = 0.052 (rho 0.003) and 0.3449 (rho 0.1) for Ge.

### Measured variables
Primary outcome:
- Rmean: mean per-day regret over T = 1000 days. Daily regret = true expected cost of the chosen path minus that of the shortest path under the day's true congestion state.
Secondary and descriptive measures (per instance and arm):
- Route switch rate: fraction of days on which the chosen path differs from the previous day's.
- Distinct edges observed over the run.
- Path-difference rate (Gw, Gs, Gl, Gc, Ge): fraction of days on which the chosen path differs from the path chosen with the 1024-sweep mean.
- Clip fraction (Gc): fraction of edge-days on which the scaled estimate fell outside [0, 1].
- Predictive log loss and Brier score of the day's estimated congestion probabilities against the true state.
- Error of the decision estimate against the 1024-sweep mean of the same day (G16d, Gw, Gs, Gl, Gc): RMS; edge-wise time-mean bias (RMS over edges of each edge's mean error, for the whole run, first half and second half); lag-1 autocorrelation across days; correlation between neighbouring edges.
Exclusion-related variables: recorded settings (window 16, shadow 1024, c, epsilon), file name, instance, rho, T; and the equality of G16d and G16 on Rmean, switch rate and distinct edges.

### Indices
- Ratio of instance means: R(A, B) = mean over instances of Rmean(A) / mean over instances of Rmean(B). Per-instance log ratios are not used.
- Recovered fraction (reported only if the Q1 check meets the 0.80 criterion): log R(Gw, G1024) / log R(G16, G1024).
- Error correspondence between G16 and Gw, on per-instance medians: RMS ratio (Gw / G16d); difference in edge-wise bias relative to G16d's RMS; difference in neighbour correlation.
- Gs/Gw RMS ratio (reported as a value).

## Analysis plan
### Statistical models
No parametric model. Each hypothesis is a ratio of instance means of Rmean (arm / reference), estimated with a paired percentile bootstrap over instances: 20000 resamples, seed 20261228, numpy linear quantiles. Instances are resampled jointly for all arms.
Contrasts:
- H1: Gw/G1024 at rho = 0.003.
- H1b: Gw/G1024 at rho = 0.1.
- H2: Gw/Gs at rho = 0.003.
Zero denominators: if a resample has a zero denominator and a positive numerator, its ratio is +infinity; if both are zero, the ratio is undefined.
Manipulation checks (all reported):
- Q1 check on the evaluation set: at rho = 0.003, G16/G1024 below 0.80 (97.5th percentile) means "met the 0.80 criterion"; at rho = 0.1, G16/G1024 above 1 (2.5th percentile) means "direction confirmed".
- Error correspondence between G16 and Gw on per-instance medians: RMS ratio between 0.8 and 1.25; difference in edge-wise bias within a quarter of G16d's RMS; difference in neighbour correlation within 0.1. Each criterion is reported separately with the fraction of instances meeting it. "Error profile reproduced" is said only if all three are met. The error definitions of G16d and Gw differ (G16d against its shadow 1024-sweep chain, Gw against the 1024-sweep mean of its own chain), and this is stated.
- Gc: Gw/Gc is not interpreted if Gc's path-difference rate falls outside +/-20% of Gw's.
Analysis code: code/dw/analyze_ex1.py at commit c6abcff8364b04773ab681cc0cb6dde1f0729854.

### Transformations
No transformations of Rmean. Ratios are computed on instance means. Per-instance log ratios are never used. Log scale is used only to define the 0.80 line and the recovered fraction.

### Inference criteria
Two-sided percentile bootstrap intervals; no p-values.
- H1 (primary, 95%): supported if the 97.5th percentile is below 0.80; refuted if the 2.5th percentile is above 0.80; otherwise inconclusive.
- H1b and H2 (secondary): Bonferroni over the two secondary hypotheses, two-sided 97.5% intervals (1.25th and 98.75th percentiles). H1b supported if the 1.25th percentile is above 1, refuted if the 98.75th percentile is below 1. H2 supported if the 98.75th percentile is below 0.95, refuted if the 1.25th percentile is above 0.95.
- Gs better than Gw is reported if the 1.25th percentile of Gw/Gs is above 1.
- A comparison is inconclusive if any resample is undefined or if a quantile used reaches +infinity.
- Nominal error rates: 5% for H1, 5% for the secondary family, at most 10% overall. Percentile intervals have only approximate coverage, so these rates are nominal.
Interpretation fixed in advance:
- H1 refuted: the 16-sweep block error does not reproduce at least 45% of the Q1 gap; hypothesis H in its main form is weakened.
- H1 inconclusive: not enough evidence; any rerun with a larger N is a separate registration.
- H1 refuted or inconclusive and H2 supported: report only the comparison between constructions; do not proceed to the next experiment.
- H1 supported and H2 refuted: no gain above 5% from dependence; do not claim that p-bit hardware is necessary.
- H1 supported and H2 inconclusive: do not claim a role for dependence.
- Both supported: proceed to EX2 (perturbation strength adapted to prediction surprise).
- H1b is used only to describe direction.

### Data inclusion and exclusion
All 192 evaluation instances are used. No outlier removal. Instances with zero regret are counted and reported, not removed.
Analysis stops and the cause is investigated (no judgement is reported until resolved) if any of the following holds: file names, instance, rho, T = 1000 or the recorded settings (window 16, shadow 1024, c, epsilon) do not match; the settings record is missing; or G16d differs from G16 on Rmean, switch rate or distinct edges.

### Missing data
If any main arm is missing for an instance, that instance is dropped from all judgements. If Gc or Ge is missing, the instance is dropped from those ratios only. Interrupted runs are re-run with the same seed, at most twice, and logged. Arm-specific failures are reported, and results are given both with and without excluding them.

### Other planned analysis
Descriptive only (no confirmatory claims): Gl, Ge, T16 and T1024 ratios; route switch rate, distinct edges, path-difference rate, clip fraction and log loss per arm; error measures pooled over instances; the recovered fraction (only if the Q1 0.80 criterion is met); the Gs/Gw RMS ratio. No arms will be added to EX1.

## Other
Independent author (no affiliation). This is the second registration in this line of work; the first is Q1 (osf.io/4keba).
Prior work and how this study differs: perturbation-based exploration (follow-the-perturbed-leader; FPL for combinatorial semi-bandits; perturbed-history exploration; ensemble sampling); combinatorial Thompson sampling with independent or correlated outcomes (Wang & Chen 2018; Perrault et al. 2020); approximate-inference Thompson sampling (Phan et al. 2019; Mazumdar et al. 2020); non-stationary bandits; physical randomness for exploration (Naruse et al. 2017). The only new element here is that the decision uses the Gibbs sampler's own finite-sample error, compared against a control that removes its dependence between edges.
Motivation: probabilistic-bit (p-bit) hardware performs Gibbs sampling quickly; this study asks whether the sampler's finite-sample error itself can serve a purpose in decision making. It is a software simulation; no hardware claim is made.
Full plan (Japanese): plans/dw/PLAN_EX1_v7.md; review log: plans/dw/点検記録_EX1_1228.md; this text: plans/dw/OSF_prereg_EX1_draft.md (same repository and branch; the plan, code and fixed parameters are at commit c6abcff, and this text was added in the next commit, 8c6b914, with no change to code or parameters).
