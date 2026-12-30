# T2a OSF registration — text to enter (plan v1.3.1, frozen e2278bc95; code 4969de866)

## Metadata
Title: Online estimation of the rate of change to set both the belief's forgetting and the sampler's decision block length, in greedy route choice on a changing grid

Description: Fifth registration in this line, after Q1 (osf.io/4keba), EX1 (osf.io/g4q6c), EX2 (osf.io/fw8h2) and T1 (osf.io/fk82v). In EX2, using a per-rho table of decision block lengths b (selected with the true rate of change rho) gave lower regret than the fixed b* = 64, but the belief used the true rho; in T1, a fixed wrong rho in the belief reversed the gain of a cue-based rule. Here the agent estimates rho online from its own noisy observations (per-edge two-state HMM likelihood on a log-rho grid, tempered by kappa and calibrated on tuning seeds), uses the posterior mean of gamma = exp(-rho) for the belief's prediction step and the posterior median of rho to look up b in the frozen EX2 table. Primary: regret of this arm (E-tab) against the same estimated belief with fixed b* = 64 (E-b*). Full plan (Japanese), code and settings: github.com/mst-design2020/pbit-local-world-model, branch claude/project-thread-gjyyf8, commit 4969de86635dfd5f660c1cc1abc698cdb5f8c4ba.

License CC BY 4.0. Subjects: Physical Sciences and Mathematics / Computer Sciences. Tags: combinatorial semi-bandit, Gibbs sampling, Ising model, non-stationary, hidden Markov model, online parameter estimation.
Study type: Simulation study. Causal interpretation: Indirect inference. Blinding: No blinding is involved.

## Research questions or hypotheses (osf_t2a/00.txt)
Background. In EX2 (osf.io/fw8h2) a per-rho table of the decision block length b (best fixed b per rho on selection seeds, using the true rate of change rho in the belief) had regret ratio 0.903 against the best single fixed b* = 64. In T1 (osf.io/fk82v) a belief with one fixed wrong rate rho_hat = 0.0151 made a cue-based rule lose to b* = 64 (1.046, 95% CI 1.033 to 1.059), while with the true rho the gain replicated (0.949).
Question. If the agent does not know rho and estimates it online from its own noisy observations, and uses the estimate both for the belief's forgetting (prediction step) and for the amount of the sampler's Monte Carlo fluctuation used for the decision (block length b looked up in the frozen table), does it have lower regret than the same estimated belief with the fixed b* = 64?
Primary estimand. G = geometric mean over the 8 rho values of (seed-mean regret of E-tab divided by seed-mean regret of E-b*).
Decision (two-sided 95% paired seed bootstrap percentile interval): supported if the 97.5th percentile is below 1 (estimating rho and looking up b wins); not supported if the 2.5th percentile is above 1 (it loses); otherwise inconclusive. No direction is predicted (two-sided); given T1, a loss is plausible. Smallest effect of interest 0.95 (descriptive flags as in T1). One primary test only.

## Explanation of foreknowledge (Foreknowledge: Data does not yet exist) (osf_t2a/01.txt)
The evaluation data (seeds 2601 to 2792) will be generated only after registration. These seeds have not been used in any stage of this line.
- Known before registration: all results of Q1, EX1, EX2 and T1, and the stage 0 tuning results of this study (seeds 2501 to 2548, never used for judgement): kappa and calibration were chosen by the pre-specified rule (results/dw/t2/stage0_summary.json, stage0_addendum.json). The coverage criterion saturated: kappa 8, 16 and 32 all had max |coverage - 0.9| = 0.10, and the tie rule picked 8; with kappa 8 the 90% interval over-covers at slow rho (1.0) and under-covers at rho 0.1 and 0.3 (0.82, 0.85), so it is not called calibrated. The best kappa per rho was not stable (2 to 16). The raw estimate was biased low, more at fast rho (mean log error -0.36 to -1.96); after the single calibration line the bias is still rho-dependent (+1.03 to -0.65), and the estimated table entry differs from the true-rho entry on 15% to 100% of days (100% at rho 0.001, b = 8 instead of 4). The calibration was fitted on the same 8 rho values used in evaluation (a favourable condition), and on kappa = 1, uncalibrated runs, so stage 0 error and coverage are not predictions for evaluation. The observed fraction is exactly 1/8 on every day, so the plan's split by high and low observation days is not applicable. Descriptive decision results (tuning seeds, not a test): E-tab / E-b* 0.905 at kappa 1 without calibration; T-tab / T-b* 0.919; with rho shifted by factors 1/4 to 4 in the prediction only, 0.906 to 0.965, in the table only, 0.919 to 0.963. Our guess for the bias (not tested) is model mismatch: the estimator assumes a refresh redraws from the edge's marginal, the world's Glauber refresh draws from the conditional given neighbours.
- The plan (versions 1 to 1.3.1) was reviewed by AI reviewers (three other AI systems and a separate instance of the drafting model); all four approved version 1.3.1 (commit e2278bc95), and then the stage 0 results and the frozen kappa and calibration (all four approved with no required fixes on 2026-12-30, record in plans/dw/t2/相談結果_T2a段0_1230.md). AI review is not a substitute for review by domain experts.
- Code frozen at commit 4969de86635dfd5f660c1cc1abc698cdb5f8c4ba: code/dw/t2est.py (estimator and T2 arm), dw2run_fast.py, gen_t2_jobs.py, run_ex2_jobs.sh, analyze_t2.py, ex2stats.py, test_t2_identity.py; settings results/dw/ex2/frozen.json and results/dw/t2/frozen_t2.json (kappa = 8, calibration = log rho = 1.2307839807442373 + 0.9777157856147538 log rho_hat). Identity checks (results/dw/t2/identity_test.json): existing arms unchanged; with the true rho the T2 arm reproduces the stored EX2 bstar and table outputs exactly.

## Additional blinding (osf_t2a/02.txt)
Computer simulation with no human or animal subjects. Unintended influences are limited by freezing the code, settings, kappa, calibration, N and the analysis script before the evaluation seeds are generated, and by running the analysis once. The analysis stops on any mismatch of seed, rho, T, arm settings, kappa, calibration, b* or warm-up length, on any missing file, and on any zero or non-finite seed-mean ratio (in the estimate or any bootstrap resample).

## Study design (osf_t2a/03.txt)
Simulation of a combinatorial semi-bandit on a changing grid; paired design with six arms, every arm on every seed and rho.
- World, observations, T = 1000 days and the 8 rho values (0.001, 0.002, 0.003, 0.01, 0.03, 0.05, 0.1, 0.3) as in EX2 and T1: 8x8 node grid (112 edges), Ising prior J = 1.2, Glauber dynamics at rate rho, greedy shortest path on estimated congestion probabilities, only the chosen path's edges observed with Gaussian noise (a = 0.5, s = 1.0).
- Chain: WG1024 (1024 sweeps per day, warm-started). Decision estimate: mean of one random block of b consecutive sweeps (b below 1024) or the 1024-sweep mean.
- Estimator: per edge, a two-state HMM with the belief's own approximation (between observations Delta days apart the edge keeps its state with probability gamma^Delta, otherwise it is redrawn from its prior marginal q_e; before its first observation it has distribution q_e; Gaussian emissions). Forward log-likelihoods summed over edges on a log-rho grid of 49 points on [0.0001, 3] (the rho range widened by one decade on each side), log-uniform prior, likelihood divided by kappa, grid labels relabelled by the calibration. Prediction uses the posterior mean of gamma; the table uses the posterior median of rho (boundaries at geometric means of neighbouring table points; at or below a boundary the lower point; outside the range the end point).
- Arms: E-tab (estimated gamma, b from the estimated median; b = b* on days 0 to 29), E-b* (estimated gamma, b = 64), E-pred/T-tab (estimated gamma, b from the true rho), S-tab (one posterior draw of rho per day for both gamma and b; b = b* on days 0 to 29), T-tab (true rho, table), T-b* (true rho, b = 64). Table and b* frozen from EX2. No arms will be added.

## Randomization (osf_t2a/04.txt)
No assignment of subjects. Worlds, base costs, noise, chain draws and block draws come from fixed seeds and do not depend on the arm (common random numbers); the S-tab draw uses its own seeded stream (RandomState([11, seed, day])). Each estimating arm runs its own estimator on its own observations.

## Data collection procedures (osf_t2a/05.txt)
All data are generated by simulation with the frozen code. Unit of analysis: one seed, all 6 arms at all 8 rho. gen_t2_jobs.py eval results/dw/t2/frozen_t2.json lists the 9216 runs; run_ex2_jobs.sh runs them (possibly split across machines with the same software versions) and logs every attempt. Collection stops when all files exist.

## Sample size (osf_t2a/06.txt)
192 seeds (2601 to 2792), each run in all 6 arms at all 8 rho: 9216 simulation runs.

## Sample size rationale (osf_t2a/07.txt)
Precision-based, the same cap as EX2 and T1. With N = 192 the half-width of the G interval was about 2.2% on the log scale in EX2 and T1. The effect under estimation is unknown, so no power calculation is made; an interval containing both 0.95 and 1 is read as possibly underpowered.

## Starting and stopping rules (osf_t2a/08.txt)
Collection starts after registration and ends when all 9216 files exist. No interim analysis, no optional stopping. Failed runs are re-run with the same command (finished files are skipped). A seed that still cannot be completed after 3 re-runs is replaced by the next unused seed from 2793 upward; the replacement list is passed to the analysis and recorded. No seed is dropped. The analysis is run once.

## Manipulated variables (osf_t2a/09.txt)
Arm (6 levels, see Study design) and rho (8 levels). The estimator's kappa (8) and calibration (log rho = 1.2307839807442373 + 0.9777157856147538 log rho_hat) are fixed from stage 0 and are not manipulated.

## Measured variables (osf_t2a/10.txt)
Per run: mean regret over 1000 days (Rmean) and over days 500 to 999 (R2); daily b; daily posterior median of rho and posterior mean of gamma; daily 5%, 50% and 95% grid indices for each kappa candidate; daily share of observed edges; per edge, the number of observations and the next-day log loss minus prior-only log loss on days after the edge was or was not observed; estimator time.

## Indices (osf_t2a/11.txt)
G and every ratio are geometric means over rho of ratios of seed means of Rmean. Estimator error: |log(median rho / rho)|. Coverage: share of days from day 300 on which the 90% interval (relabelled grid) contains the true rho.

## Statistical models (osf_t2a/12.txt)
No parametric model. Paired percentile bootstrap over seeds: one seed is one block of 8 rho x 6 arms, and every resample draws whole blocks; 20000 resamples, numpy seed 20270201. Code: code/dw/analyze_t2.py at commit 4969de86635dfd5f660c1cc1abc698cdb5f8c4ba, run as: analyze_t2.py 192 2601 20000 20270201.

## Transformations (osf_t2a/13.txt)
Logarithms of ratios of seed means, averaged over rho and exponentiated (geometric mean). Days 0 to 499 are summarised as 2 x Rmean - R2 for one descriptive comparison.

## Inference criteria (osf_t2a/14.txt)
- Primary: two-sided 95% percentile interval of G, decision as stated under Hypotheses. Percentile intervals have approximate coverage.
Interpretation fixed in advance:
- Supported: estimating rho and looking up b beats fixed b* = 64 under the same estimated belief; reported together with the cost of estimation (E-tab / T-tab).
- Inconclusive: the stage 0 results (accuracy needed, from the deliberate shifts) and the estimator error are set side by side to describe whether estimation is not accurate enough or the table's gain itself is small.
- Not supported: under the estimated belief, importing the table costs regret; causes are described with the descriptive ratios (not an exact decomposition), and the 16x16 follow-up is not run.

## Data inclusion and exclusion (osf_t2a/15.txt)
All seeds are used; no outlier removal; zero-regret runs are counted and reported (ratios are taken between seed means). The analysis stops on any condition listed under Additional blinding.

## Missing data (osf_t2a/16.txt)
No seed is dropped. Missing files stop the analysis; failed runs are re-run, and a seed that cannot be completed after 3 re-runs is replaced from 2793 upward (explicit, recorded list).

## Other planned analysis (osf_t2a/17.txt)
Descriptive only (same bootstrap, intervals reported): per-rho E-tab / E-b* (always reported); E-tab / T-tab, E-b* / T-b*, E-tab / T-b*; E-pred/T-tab / E-b* and E-tab / E-pred/T-tab (arms have different estimator trajectories, so these are not an exact decomposition and are not multiplied or read as isolated causal effects); T-tab / T-b* (replication of EX2's 0.903); S-tab / E-tab overall and by half (expected to differ early and at slow rho); estimator error at days 100, 300 and 999, coverage from day 300, share of days on which the estimated median looks up a different table entry than the true rho; observation bias as in stage 0 (strata by min(q_e, 1 - q_e) quartiles, difference to prior-only log loss). After the judgement, an interpolated-table arm (log b linear in log rho, rounded to a power of two) is run on seeds 2601 to 2648 and compared with E-tab.

## Other (osf_t2a/18.txt)
Independent author (no affiliation). Fifth registration in this line (Q1 osf.io/4keba, EX1 osf.io/g4q6c, EX2 osf.io/fw8h2, T1 osf.io/fk82v).
Prior work: change-point Thompson sampling (Mellor & Shapiro 2013); sequential Monte Carlo bandits with unknown dynamics parameters (Urteaga & Wiggins, arXiv:1808.02933); discounted Thompson sampling (Raj & Kalyani, arXiv:1707.09727; Qi, Wang & Zhu 2023, arXiv:2305.10718); adaptive forgetting (Lu, Adams & Kantas, arXiv:1712.03134); Predictive Sampling (Liu, Van Roy & Xu, arXiv:2205.01970). Brain research used only as motivation: volatility estimation and learning rate (Behrens et al. 2007; Piray & Daw 2021). These estimate dynamics to set the belief's forgetting; here the same estimate also sets the amount of the sampler's own Monte Carlo fluctuation used for the decision, on a combinatorial action space with an Ising-type posterior at fixed compute.
Limitations stated in the plan: the estimator uses the independent-refresh approximation and sums correlated edges (kappa only tempers it; the posterior is not called a calibrated Bayesian posterior); the prior range is built from the evaluation rho set; the evaluation rho equal the table's grid points (favourable).
Motivation: probabilistic-bit (p-bit) hardware performs Gibbs sampling quickly. Software simulation only; no hardware claim.
Full plan (Japanese): plans/dw/t2/PLAN_T2a_v1.md (version 1.3.1); review log: plans/dw/t2/相談結果_T2構想v01_1230.md; implementation note: plans/dw/t2/実装の注記_T2a_1230.md.
