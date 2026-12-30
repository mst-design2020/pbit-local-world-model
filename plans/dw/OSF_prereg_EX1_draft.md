# OSF Preregistration draft — EX1: does the sampler's own Monte Carlo error act as exploration?

(Template: OSF Preregistration. Fields below follow its sections. Full plan in Japanese: plans/dw/PLAN_EX1_v7.md.)

## Title
Finite-sample Monte Carlo error of a warm-started Gibbs Ising belief as implicit exploration in greedy route choice on a changing grid

## Description
This follows our registration Q1 (osf.io/4keba). In Q1, raising the sweeps per decision from k = 16 to k = 1024 improved next-day predictive log loss by about 11%. Greedy regret got worse, though: the ratio G1024/G16 was 1.63 at ρ = 0.003 and 0.83 at ρ = 0.1. At k = 1024 the greedy policy also switched routes less often and observed fewer distinct edges. Our hypothesis H is that the Monte Carlo error left in the k = 16 Rao–Blackwell mean perturbs the greedy decision each day and acts as implicit exploration, similar to follow-the-perturbed-leader. The belief's field does not depend on k.

In EX1 the belief and its chain are those of WG-1024; only the estimate used for the greedy decision changes. Gw uses one randomly drawn 16-sweep block of the day's chain, the same block for all edges. Gs draws a block independently for each edge, which keeps each edge's error on the same chain but removes the dependence between edges. This is an artificial control. Because the arms observe different edges, their beliefs diverge, so the realised error sizes may differ. Auxiliary and descriptive arms are listed under Design.

## Status at registration (disclosed)
- Earlier pilots (one instance, 60 days) and a selection set (instances 1701–1716, ρ 0.003 and 0.1) have been run and inspected. The selection set was used only to fix c for Gc and ε for Ge, and to report the expected power. It is not used for any confirmatory test, and N was fixed in advance rather than derived from it.
- In the selection set, Gw/G1024 at ρ = 0.003 was 0.63, but this set is small and not confirmatory.
- The evaluation set (instances 1801–1992) has not been run.
- The plan went through seven rounds of review (two other AI reviewers and a separate model instance). The design has been unchanged since version 3.
- Code frozen at https://github.com/mst-design2020/pbit-local-world-model, branch claude/project-thread-gjyyf8, commit c6abcff8364b04773ab681cc0cb6dde1f0729854. Files: code/dw/dw2run.py, choose_ex1.py, run_ex1_eval.sh, analyze_ex1.py, results/dw/ex1/eval_cfg.json. Environment: Python 3.13.18, NumPy 2.5.3.
- Some selection-set files were made before two record-only fields were added to the code. We re-ran three of them with the frozen code and they matched exactly. The others rely on seed determinism.

## Hypotheses
All ratios are instance-mean greedy regret, arm / reference.
- H1 (primary), ρ = 0.003, Gw/G1024.
  - Supported if the 97.5% bootstrap point is below 0.80.
  - Refuted if the 2.5% point is above 0.80.
  - Otherwise inconclusive.
  - The line 0.80 is the rounded geometric midpoint of Q1's 0.61 and 1, so support means that at least about 45% of the Q1 gap (log scale) is reproduced.
- H1b (secondary), ρ = 0.1, Gw/G1024 > 1.
  - Supported if the 1.25% point is above 1.
  - Refuted if the 98.75% point is below 1.
- H2 (secondary), ρ = 0.003, Gw/Gs < 0.95.
  - Supported if the 98.75% point is below 0.95.
  - Refuted if the 1.25% point is above 0.95.
  - Support means only that the dependence-preserving construction beats the dependence-removed one by more than 5%. It does not mean a causal effect of correlation alone.
- H1b and H2 use Bonferroni over the two secondary hypotheses, with two-sided 97.5% intervals.
- The nominal error rates are 5% for H1, 5% for the secondary family and at most 10% overall. Percentile intervals have only approximate coverage, so these rates are nominal.

## Design
- Grid: 8×8 (112 edges), J = 1.2, medium SNR, T = 1000 days, ρ ∈ {0.003, 0.1}.
- Common random numbers across arms. Each instance has its own world, map costs, observation noise and sampler seed.
- Main arms:
  - G16: WG16, greedy.
  - G16d: same decisions as G16, plus a 1024-sweep shadow chain for error diagnostics.
  - G1024: WG1024, greedy.
  - Gw and Gs: as described above.
  - Gl: the last block of the day's chain (descriptive).
  - T16 and T1024: Thompson sampling.
- Auxiliary arm Gc: the Gs deviations from the 1024-sweep mean are scaled by c and clipped to [0, 1].
  - c is chosen on the selection set so that the rate of days on which the chosen path differs from the 1024-mean path matches Gw's. The grid is c ∈ {0.25, 0.5, 0.75, 1, 1.25, 1.5, 2}, with piecewise-linear interpolation and no extrapolation.
  - Fixed values: c = 1.3457 at ρ = 0.003 and 1.0615 at ρ = 0.1.
  - Gw/Gc is not interpreted if Gc's rate falls outside ±20% of Gw's.
- Descriptive arm Ge: a random-cost path mixture. With probability ε, the path uses costs whose congestion probabilities are replaced by uniform random numbers.
  - ε equals Gw's path-difference rate on the selection set: 0.052 at ρ = 0.003 and 0.3449 at ρ = 0.1.
  - Ge's realised rate is smaller than ε.

## Sample size
- N = 192 instances (seeds 1801–1992), fixed in advance.
- Planning value: we use Q1's bootstrap SD of the log ratio (0.73 per √instance) as a proxy. This is an approximation and does not guarantee power.
  - With SD 0.73, N = (2.80·SD / ln(0.80/r))² gives 80% power for support when the true ratio r ≤ 0.69.
  - With the selection-set SD of 0.87, this becomes r ≤ 0.67.
  - Refutation has the same power only for r ≥ about 0.93, so results between these values are likely to be inconclusive.
- H2 is expected to be under-powered.

## Measured variables
- Primary: mean regret per day (Rmean).
- Also recorded: route switch rate, distinct edges observed, path-difference rate, clip fraction, predictive log loss.
- Error of the decision estimate against a longer reference: RMS, edge-wise time-mean bias (whole run, first half and second half), lag-1 autocorrelation across days, and correlation between neighbouring edges.

## Analysis
- Ratio of instance means, using a paired bootstrap over instances: 20000 resamples, seed 20261228, numpy linear quantiles.
- If a resample has a zero denominator and a positive numerator, its ratio is +∞. If both are zero, the ratio is undefined.
- A comparison is inconclusive if any resample is undefined or if a quantile used reaches +∞.
- Instances with zero regret are counted and reported. Per-instance log ratios are never used.
- Q1 check on the evaluation set:
  - At ρ = 0.003, G16/G1024 below 0.80 (97.5% point) means "met the 0.80 criterion".
  - At ρ = 0.1, G16/G1024 above 1 (2.5% point) means "direction confirmed".
  - The recovered fraction log(Gw/G1024)/log(G16/G1024) is reported only if the 0.80 criterion is met.
- Error correspondence between G16 and Gw is judged on per-instance medians:
  - RMS ratio between 0.8 and 1.25.
  - Difference in edge-wise bias within a quarter of G16's RMS.
  - Difference in neighbour correlation within 0.1.
  - Each criterion is reported separately, together with the fraction of instances meeting it. "Error profile reproduced" is said only if all three are met.
  - The definitions of G16d's and Gw's errors differ, and this is stated.
- The Gs/Gw RMS ratio is reported as a value.

## Missing data and checks
- If any main arm is missing for an instance, that instance is dropped from all judgements. If Gc or Ge is missing, the instance is dropped from those ratios only.
- Interrupted runs are re-run with the same seed, at most twice, and logged.
- Arm-specific failures are reported, and results are given both with and without excluding them.
- Analysis stops and the cause is investigated if any of the following holds:
  - File names, ρ, T or the recorded settings do not match.
  - G16d's decisions differ from G16's.

## Interpretation and next steps (fixed in advance)
- H1 refuted: report that the 16-sweep block error does not reproduce at least 45% of the Q1 gap. Hypothesis H in its main form is weakened.
- H1 inconclusive: report that there is not enough evidence. Any rerun with a larger N would be a separate registration.
- H1 refuted or inconclusive, and H2 supported: report only the comparison between constructions. Do not proceed to the next experiment.
- H1 supported and H2 refuted: report that there is no gain above 5% from dependence. Do not claim that p-bit hardware is necessary.
- H1 supported and H2 inconclusive: do not claim a role for dependence.
- Both supported: proceed to EX2, which adapts the perturbation strength to prediction surprise.
- Gs better than Gw (1.25% point > 1): report that removing dependence helped.
- H1b is used only to describe direction.
- No arms will be added to EX1.

## Other
Independent author (no affiliation). Prior work and how this study differs: perturbation-based exploration (FTPL; FPL for combinatorial semi-bandits; PHE; ensemble sampling); combinatorial Thompson sampling with independent or correlated outcomes (Wang & Chen 2018; Perrault et al. 2020); approximate-inference TS (Phan et al. 2019; Mazumdar et al. 2020); non-stationary bandits; physical randomness for exploration (Naruse et al. 2017). The only new element here is that the decision uses the Gibbs sampler's own finite-sample error, compared against a control that removes its dependence between edges.
