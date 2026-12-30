# T1 OSF registration — text to enter (plan v2.2, frozen commit 542454bce)

## Metadata
Title: Transfer of a cue-based decision block length rule to a belief with a misspecified rate of change, in greedy route choice on a changing grid

Description: Fourth registration in this line, after Q1 (osf.io/4keba), EX1 (osf.io/g4q6c) and EX2 (osf.io/fw8h2). In EX2, a fixed hand-designed rule D_A (cue: rate of change of the chosen route) set the decision block length b of a warm-started Gibbs sampler and had lower regret than the selected fixed b* = 64 (G = 0.959, 95% CI 0.938 to 0.982), but the belief used the true rate of change rho. Here the belief uses one fixed, wrong rate rho_hat = 0.0151 (geometric mean of the rho grid) in every arm, and the frozen D_A is compared with the frozen b* = 64. A 2x2 design (belief true rho or rho_hat, rule D_A or b*) on the same seeds separates the harm of the wrong belief from the effect of the rule. Full plan (Japanese), code and settings: github.com/mst-design2020/pbit-local-world-model, branch claude/project-thread-gjyyf8, commit 542454bce.

License CC BY 4.0. Subjects: Physical Sciences and Mathematics / Computer Sciences. Tags: combinatorial semi-bandit, exploration, Gibbs sampling, Ising model, non-stationary, model misspecification.
Study type: Simulation study. Causal interpretation: Indirect inference. Blinding: No blinding is involved.

## Research questions or hypotheses (osf_t1/00.txt)
Background. In EX2 (osf.io/fw8h2) the rule D_A chose the decision block length b each day from an observable cue (EWMA of whether the route chosen on the 1024-sweep mean changed from the previous day): log2 b = clip(5.5 + 2.5 z, 0, 10). Against the fixed b* = 64 selected on selection seeds, G = geometric mean over 8 rho of (seed-mean D_A / seed-mean b*) = 0.959 [0.938, 0.982] (supported; not below 0.95). In EX2 the belief (prediction step of the warm-started Gibbs sampler, gamma = exp(-rho)) used the true rho, so a lookup table of b by rho was implementable and was better (0.903); D_A recovered about 41% [20, 62] of the table's gain without rho in the rule. The cue may track rho.

Question. When the belief uses a wrong rate of change, does the frozen D_A still have lower regret than the frozen b* = 64?

Scope stated in advance.
- This is a transfer (robustness) test of two frozen procedures; nothing is re-tuned. Under rho_hat neither b* = 64 nor the true-rho table is guaranteed to be best; the table is not run and is not called an oracle.
- It does not test whether D_A is the best method when rho is unknown. Methods that estimate the rate and adapt the forgetting (e.g. adaptive forgetting factors) are planned for a later registration (T2), together with worlds where rho changes over time.
- Same compute in every arm (1024 sweeps per day); no compute or hardware claim. One problem (8x8 node grid).

Change from EX2. Exactly one change: the belief's rate is set to rho_hat = 0.015098 (geometric mean of the 8 EX2 rho values, computed from the frozen settings without data) in the rho_hat arms. With the option unset the code output is bit-identical to EX2 (checked on 5 EX2 evaluation runs with the option unset and with rho_hat = rho; results/dw/t1/identity_test.json). The misspecification is in opposite directions: the belief forgets too fast for rho = 0.001 to 0.01 and too slowly for rho = 0.03 to 0.3; |log(rho/rho_hat)| is 0.41 and 0.69 at rho = 0.01 and 0.03 and 2.71 and 2.99 at the ends.

Arms (all on the same seeds and worlds; common random numbers for world, noise, chain and block draws): D_A, bstar (b = 64), G1024 (b = 1024), Gw (b = 16), all with the rho_hat belief; D_A_true and bstar_true with the true-rho belief.

Primary hypothesis. G_hat = geometric mean over the 8 rho of (seed-mean D_A / seed-mean bstar), both with the rho_hat belief.
- Supported (D_A has lower regret) if the 97.5th percentile of the bootstrap distribution of G_hat is below 1.
- Not supported (D_A has higher regret) if the 2.5th percentile is above 1.
- Otherwise inconclusive.
- Reported, not a test (smallest effect of interest 0.95, as in EX2): 97.5th percentile below 0.95 means a gain of 5% or more; 2.5th percentile above 0.95 means no 5% gain; an interval containing both 0.95 and 1 is read as possibly underpowered.
There are no secondary hypothesis tests.

## Explanation of foreknowledge (Foreknowledge: Data does not yet exist) (osf_t1/01.txt)
The T1 data (seeds 2301 to 2492) will be generated only after registration. These seeds have not been used in any stage of this line.
- Known before registration: all EX2 results (selection, power and evaluation seeds), including G = 0.959 [0.938, 0.982] with the true-rho belief, per-rho ratios 0.871, 0.937, 0.938, 0.997, 1.030, 1.013, 0.958, 0.941, and the post-judgement descriptives (D_A changes b on 1-3% of days; its cue is damped in fast worlds). No run with a misspecified belief has been made except the 5 identity checks, which used rho_hat = rho.
- The design came from a consultation on the EX2 results with three AI reviewers (two other AI systems and a separate instance of the drafting model), followed by plan versions 1, 2, 2.1 and 2.2; all three approved version 2.2. AI review is not a substitute for review by domain experts.
- Code frozen at commit 542454bce: code/dw/dw2run_fast.py (DW_RHO_HAT option), gen_t1_jobs.py, run_ex2_jobs.sh, analyze_t1.py, ex2stats.py, test_t1_identity.py; settings results/dw/ex2/frozen.json. Environment: Python 3.13.18, NumPy 2.5.3, Numba 0.68.1.

## Additional blinding (osf_t1/02.txt)
Computer simulation with no human or animal subjects. Unintended influences are limited by freezing the code, settings, rho_hat, N and the analysis script before the T1 seeds are generated, and by running the analysis once. The analysis stops on any mismatch of seed, rho, T, recorded rho_hat, recorded rule settings or recorded block length, on any missing file, on any zero or non-finite seed-mean ratio (in the estimate or any bootstrap resample), and if the recomputed EX2 G differs from the reported value.

## Study design (osf_t1/03.txt)
Simulation of a combinatorial semi-bandit on a changing grid; paired 2x2 design plus two reference arms (every arm on every seed and rho).
- World, observations, T = 1000 days and the 8 rho values (0.001, 0.002, 0.003, 0.01, 0.03, 0.05, 0.1, 0.3) as in EX2: 8x8 node grid (112 edges), Ising prior J = 1.2, Glauber dynamics at rate rho, greedy shortest path on estimated congestion probabilities, only the chosen path's edges observed.
- The chain is that of WG1024 (1024 sweeps per day) in every arm; the belief's prediction step uses gamma = exp(-rho_hat) in the rho_hat arms and exp(-rho) in the true-rho arms. The decision estimate is the mean of one random block of b consecutive sweeps (b below 1024) or the 1024-sweep mean (b = 1024).
- D_A frozen as in EX2 (cue A, half-life 100 days, m = 5.5, s = 2.5, mu = 0.11513, sd = 0.12131, b = b* on days 0-29); full values in frozen.json.
- Arms: D_A, bstar (b = 64), G1024 (b = 1024), Gw (b = 16) with the rho_hat belief; D_A_true and bstar_true with the true-rho belief. No arms will be added.

## Randomization (osf_t1/04.txt)
No assignment of subjects. Worlds, base costs, noise, chain draws and block draws come from fixed seeds and do not depend on the arm or the belief, so arms are compared on identical worlds (common random numbers); the chains diverge once the beliefs differ.

## Data collection procedures (osf_t1/05.txt)
All data are generated by simulation with the frozen code. Unit of analysis: one seed, all 6 arms at all 8 rho. gen_t1_jobs.py 192 2301 lists the 9216 runs; run_ex2_jobs.sh runs them (possibly split across machines with the same software versions) and logs every attempt. Collection stops when all files exist.

## Sample size (osf_t1/06.txt)
N = 192 seeds (2301 to 2492), 6 arms, 8 rho (9216 runs).

## Sample size rationale (osf_t1/07.txt)
N is set by precision, not by a power calculation, because the effect under the misspecified belief is unknown. In EX2 (same design, N = 192) the half-width of the 95% interval of G was about 2.2% on the log scale. N = 192 is the same cap as in EX2. If the interval contains both 0.95 and 1, the result is reported as possibly underpowered.

## Starting and stopping rules (osf_t1/08.txt)
Collection starts after registration and ends when all 9216 files exist. No interim analysis, no optional stopping. Failed runs are re-run with the same command (finished files are skipped). A seed that still cannot be completed after 3 re-runs is replaced by the next unused seed from 2493 upward; the replacement list is passed to the analysis and recorded. No seed is dropped. The analysis is run once.

## Manipulated variables (osf_t1/09.txt)
1. Belief rate: true rho or rho_hat = 0.015098.
2. Decision block length rule: D_A (frozen) or fixed b (64; also 1024 and 16 as references under rho_hat).
3. Rate of change rho (8 values).

## Measured variables (osf_t1/10.txt)
Primary: Rmean, mean per-day regret over 1000 days (true expected cost of the chosen path minus that of the day's shortest path).
Descriptive: daily b chosen by D_A; cue values; predictive scores.

## Indices (osf_t1/11.txt)
Seed-mean ratios and geometric means over rho of seed-mean ratios. Per-seed log ratios are not used.

## Statistical models (osf_t1/12.txt)
No parametric model. Paired percentile bootstrap over seeds (seeds resampled jointly across rho and arms), 20000 resamples, numpy seed 20270101; linear quantiles. Code: code/dw/analyze_t1.py at commit 542454bce, run as: analyze_t1.py 192 2301 20000 20270101 0.9 4.

## Transformations (osf_t1/13.txt)
Logs of seed-mean ratios only.

## Inference criteria (osf_t1/14.txt)
- Primary: two-sided 95% percentile interval of G_hat, decision as stated under Hypotheses (identical definition and rule to EX2 H1). Percentile intervals have approximate coverage.
- G_true (true-rho belief, D_A_true / bstar_true) is labelled with the same rule for interpretation only; it is not an additional test.
Interpretation fixed in advance (the comparator is b* = 64 only):
- G_hat supported, G_true supported: with this wrong belief, D_A keeps its gain over b* = 64 (this rho_hat, this problem).
- G_hat supported, G_true inconclusive or not supported: a gain is shown under rho_hat but not under the true rho; the difference between them is not tested (the interaction interval is descriptive).
- G_hat inconclusive, G_true supported: no gain of D_A can be shown under the wrong belief; if the interval contains both 0.95 and 1, read as possibly underpowered.
- G_hat not supported (any G_true): under the wrong belief D_A has higher regret than b* = 64.
- G_hat inconclusive, G_true inconclusive or not supported: T1 cannot answer its question; the exploratory difference log G_true(T1) minus log G(EX2) is reported with its interval: if it contains 0, read as "the EX2 gain is small and not resolved at this N"; if it is above 0, read as "the EX2 gain was smaller on new seeds (exploratory)".
- If G1024 or Gw is better than b* = 64 under rho_hat (97.5th percentile of the overall G1024/bstar or Gw/bstar below 1; point estimate alone reported as reference), a supported primary is read as "D_A beats b = 64", not as beating fixed b in general.
- If the harm of the wrong belief is large for both rules and the D_A/bstar difference disappears, read as "belief error dominates; the rules cannot be told apart".
- Rule collapse: for D_A under rho_hat, on days t from 30 (counted from 0), per rho: shares of days at b = 1 and at b = 1024, share of days whose b differs from the previous day, share of the most frequent b (per seed, averaged over seeds). A rho is "collapsed" if the b = 1 plus b = 1024 share, or the most-frequent-b share, is at least 0.9. If 4 or more of the 8 rho are collapsed, G_hat is read as a comparison between fixed block lengths.

## Data inclusion and exclusion (osf_t1/15.txt)
All seeds are used; no outlier removal; zero-regret runs are counted and reported (ratios are taken between seed means). The analysis stops on any condition listed under Additional blinding.

## Missing data (osf_t1/16.txt)
No seed is dropped. Missing files stop the analysis; failed runs are re-run, and a seed that cannot be completed after 3 re-runs is replaced from 2493 upward (explicit, recorded list).

## Other planned analysis (osf_t1/17.txt)
Descriptive, in analyze_t1.py (same bootstrap): G_true; harm of the wrong belief for each rule (D_A/D_A_true, bstar/bstar_true); interaction G_hat/G_true; per-rho ratios with intervals and absolute differences under both beliefs, also listed in order of |log(rho/rho_hat)| (no subgroup tests); G1024/bstar and Gw/bstar overall and per rho, and which of the three fixed b is best under rho_hat; rule-b statistics for D_A and D_A_true; zero-regret counts; exploratory replication check log G_true(T1) minus log G(EX2) with an interval from independent bootstraps (EX2 recomputed from its raw files, bootstrap seed 20270102). Exploratory, after the judgement, in a separate script: shift of the cue distribution and time series of b and cue.

## Other (osf_t1/18.txt)
Independent author (no affiliation). Fourth registration in this line (Q1 osf.io/4keba, EX1 osf.io/g4q6c, EX2 osf.io/fw8h2).
Prior work: adaptive forgetting factors for dynamic bandits (Lu, Adams & Kantas, arXiv:1712.03134); discounted Thompson sampling (Qi, Wang & Zhu 2023, arXiv:2305.10718); sliding-window and discounted UCB (Garivier & Moulines 2011); Bandit-over-Bandits (Cheung, Simchi-Levi & Zhu 2019); Thompson sampling under model misspecification (Dai 2025, arXiv:2505.14913; Dai, Chen & Qian 2026, arXiv:2602.17086). Brain research used only as motivation: joint estimation of volatility and stochasticity (Piray & Daw 2021). These adapt the belief's forgetting; here the belief's rate is left wrong and fixed, and only the amount of the sampler's own Monte Carlo noise used for the decision is set from an observable cue.
Motivation: probabilistic-bit (p-bit) hardware performs Gibbs sampling quickly. Software simulation only; no hardware claim.
Full plan (Japanese): plans/dw/PLAN_T1_v2.md (version 2.2); consultation: plans/dw/相談結果_EX2結果と次_1230.md; review log: plans/dw/点検記録_T1_1230.md.

