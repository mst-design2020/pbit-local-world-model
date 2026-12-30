# T2a stage 0 results and frozen values — review request (2026-12-30)

Plan: plans/dw/t2/PLAN_T2a_v1.md (v1.3.1, frozen e2278bc95), approved by all four reviewers.
Stage 0 is tuning only (seeds 2501–2548, N=48 per rho). No evaluation seed (2601–) has been run.
Outputs: results/dw/t2/stage0/ (8448 runs, 0 failures, 4 shards), summary results/dw/t2/stage0_summary.json,
frozen values results/dw/t2/frozen_t2.json, analysis code code/dw/analyze_t2_stage0.py (run once on clean code).

## 1. Frozen values (by the pre-specified rule)

- kappa = 8, calibration applied: log rho = 1.2308 + 0.9777 * log rho_hat (fit on all 48 seeds, days >= 300, Ebs and Etab pooled).
- Rule (plan §stage 0a): for each kappa, apply calibration only if 24/24 seed cross-validation lowers the mean |log error| and c1 > 0; then choose the kappa minimizing max over rho of |coverage(90% interval) - 0.9|; ties -> smaller kappa.

| kappa | calibrate | c0, c1 | CV mean abs log err raw -> cal | 90% coverage by rho (0.001 … 0.3) | max dev |
|---|---|---|---|---|---|
| 1 | yes | 0.65, 0.88 | 1.38 -> 0.73 | .75 .75 .72 .58 .46 .48 .45 .31 | 0.59 |
| 2 | yes | 0.80, 0.90 | 1.37 -> 0.73 | .92 .87 .85 .78 .64 .61 .61 .52 | 0.38 |
| 4 | yes | 0.98, 0.93 | 1.37 -> 0.74 | .99 .96 .97 .98 .83 .76 .71 .72 | 0.19 |
| **8** | yes | 1.23, 0.98 | 1.37 -> 0.77 | 1.0 1.0 1.0 1.0 .97 .95 .82 .85 | 0.10 |
| 16 | yes | 1.59, 1.05 | 1.36 -> 0.83 | 1.0 1.0 1.0 1.0 1.0 1.0 .96 .93 | 0.10 |
| 32 | yes | 2.12, 1.17 | 1.34 -> 0.89 | all 1.0 | 0.10 |

Points we want you to check:
1. The criterion saturates: kappa 8, 16 and 32 all reach max dev 0.10 because coverage is 1.0 at slow rho (|1.0 - 0.9| = 0.1). The tie rule picks 8. kappa=8 under-covers at rho 0.1 (0.82) and 0.3 (0.85) and over-covers at slow rho. We follow the frozen rule and will report this; we will describe the interval as "approximately calibrated on average, over-covering at slow and under-covering at fast rho", not as calibrated.
2. kappa is not stable across rho: the best kappa per rho is 2, 2, 2, 4, 8, 8, 16, 16.

## 2. What the estimator does (descriptive, kappa=8, raw median before calibration, days >= 300)

- The raw estimate is biased low, more so at fast rho: mean (log rho_hat - log rho) = -0.36, -0.82, -1.06, -1.42, -1.62, -1.71, -1.89, -1.96 (factor 0.70 to 0.14).
- One calibration line (slope ~0.98) shifts all rho by about x3.4, so after calibration slow rho is over-shifted and fast rho under-shifted; residual mean |log error| ~0.77 (about a factor 2).
- Our guess (not tested): model mismatch. The estimator assumes each refresh draws the edge from its marginal q; the world's Glauber refresh draws from the conditional given neighbours (J=1.2), which more often leaves the edge unchanged, so the apparent change rate is lower than rho.
- Observation coverage: 12.5% of edge-days observed; on average 55–70 of 112 edges are never observed in a run. Next-day log loss minus prior-only log loss is negative (better than prior) for both observed and never-observed edges in all q quartiles (observed: -0.02 to -0.63; unobserved: -0.01 to -0.24).

## 3. Decision results in stage 0 (tuning only, descriptive)

- 0a (kappa=1, no calibration): Etab/Ebs = 0.905 (per rho 0.82, 0.71, 0.87, 0.97, 0.96, 1.02, 0.97, 0.96).
- 0b baseline with true rho: Ttab/Tbs = 0.919 (per rho 0.82, 0.75, 0.97, 1.00, 0.99, 1.00, 0.96, 0.90).
- 0b prediction-only rho shift by k (table uses true rho): PkTtab/PkTbs = 0.906 (k=1/4), 0.927 (1/2), 0.909 (2^-0.5), 0.939 (2^0.5), 0.965 (2), 0.946 (4).
- 0b table-only shift (prediction uses true rho): TkTtab/Tbs = 0.940, 0.937, 0.936, 0.919, 0.926, 0.963.
- Reading: the table's gain over b* survives rho errors up to a factor 4 in either part; it shrinks most when rho is over-estimated by x2–x4. Stage 0 seeds overlap with tuning, so none of this is a test.

## 4. Evaluation-code dry run

code/dw/analyze_t2.py was run on a 2-seed, real-format evaluation (all 6 arms × 8 rho, T=1000, seeds 2501–2502 = stage 0 seeds, written to /tmp, flagged dry_run). It ran end to end with frozen kappa/calibration checks, no NaN. Numbers are not interpreted. Small code fixes before freezing: the calibration value is written "c0:c1" (the job runner splits env on commas); identity test re-run after the change: all_ok.

## 5. Question

Do you approve proceeding with these frozen values (kappa=8, calibration 1.2308 + 0.9777 log rho_hat) to OSF registration and then the evaluation (6 arms × 8 rho × seeds 2601–2792), with the two points in §1 and the bias in §2 stated in the registration? Please answer "proceed" or "fix first" with required fixes.
