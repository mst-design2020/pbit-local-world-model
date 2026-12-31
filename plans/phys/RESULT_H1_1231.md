# H1 result: accuracy gate for a bootstrap particle filter on a partially observed, time-changing Ising field

Registration: https://osf.io/87w5x (OSF Preregistration, submitted 2026-12-31 00:03 UTC, before any evaluation
data were generated). Plan: plans/phys/PLAN_H1_v2_4.md. Code at registration: commit 7b13b84c0 (the registered text cites 688eace85; 7b13b84c0 only adds the disclosed
sensitivity line to h1_analyze.py's output).
Evaluation: results/phys/h1_eval_runs.json (888 jobs); analysis results/phys/h1_eval_summary.json
(code/phys/h1_analyze.py, run once, commit a36bffd2d).

## Decision (primary combination L = 4, beta_c, m_obs = 4, q = 0.05, r_obs = 0.5; 24 world seeds)

Reading **(a)**: the bootstrap PF passes at N = 128 and both cheap filters fail. By the registered readings, a cost
study (P4b) follows.

Median Delta/G over seeds, bootstrap 95% interval, fraction of seeds at or below 0.1:

| filter | sensor score | hidden-site score | passes |
|---|---|---|---|
| mean-field | 0.254 [0.220, 0.302], 0.00 | 0.250 [0.232, 0.272], 0.00 | no |
| block (Boyen-Koller, 2x2) | 0.121 [0.103, 0.146], 0.29 | 0.091 [0.077, 0.102], 0.67 | no (sensor) |
| PF N = 64 | 0.100 [0.088, 0.116], 0.50 | 0.113 [0.100, 0.122], 0.33 | no |
| PF N = 128 | 0.050 [0.045, 0.057], 1.00 | 0.072 [0.066, 0.080], 0.92 | **yes** |
| PF N = 256 | 0.027 [0.022, 0.031], 1.00 | 0.040 [0.038, 0.044], 1.00 | yes |
| PF N = 1024 | 0.006 [0.005, 0.007], 1.00 | 0.012 [0.010, 0.013], 1.00 | yes |

How close the call is: the block filter fails on the sensor score only (0.121; its interval lies above 0.1, but 29%
of seeds are at or below 0.1) and passes the hidden-site score (0.091). The decision therefore rests on the block
filter's sensor predictive score. The registered rule is a point-estimate gate; we do not claim more than that the
block filter's median sensor ratio exceeded 0.1 on these 24 seeds. PF N = 64 is at the gate on the sensor score
(0.100) and fails on the hidden-site score.

Exact-filter gain on the primary (seed 101, per observation): sensor log-loss 1.330 vs prior 2.003 nats; hidden
site 0.232 vs ln 2 = 0.693 nats.

## Sensitivity disclosed at registration

Primary under the fraction-of-prior-loss reading (m_obs = 2, q = 0.05, r_obs = 0.5): both cheap filters fail
(block filter sensor 0.196, hidden 0.241), PF passes at N = 64. Same reading (a).

## Secondary (reported, not used for the decision)

- L = 4, beta_c, 18 combinations: a cheap filter passes in 6, always the block filter (4 with r_obs = 2; 2 with
  m_obs = 4, r_obs = 1, q = 0.05 and 0.1); the mean-field filter passes in 2 (m_obs = 4, r_obs = 2, q = 0.05 and 0.1).
  The PF passes with N of at most 128 in all 18. Cheap filters pass in 0 of 6 combinations at r_obs = 0.5, 2 of 6
  at r_obs = 1 and 4 of 6 at r_obs = 2, as in development.
- L = 3, 18 combinations: a cheap filter passes in 6 (block in all 6: 5 with r_obs = 2, 1 with m_obs = 4, q = 0.05,
  r_obs = 1; mean-field in 2: m_obs = 4, r_obs = 2, q = 0.05 and 0.1); the PF passes with N of at most 128 in all 18.
- beta = 0.3 on the primary: no cheap filter passes; the PF needs N = 512 (512: 0.020 / 0.085). At this
  temperature the exact hidden-site gain is small (seed 101: 0.515 vs 0.693 nats), so the ratio is sensitive to
  small absolute errors; we read this as a denominator effect, not tested.
- PF diagnostics on the primary: ESS before resampling at N = 128, median 95.9, 5th percentile 11.4. Clipping
  (hidden sites where all particles agree) per observation 0.039 sites at N = 128, cost below 1e-4 nats per
  observation; at N = 16, 4.7 sites and 0.011 nats.
- Hidden-site RMSE of marginals against exact: mean-field 0.098, block 0.056, PF N = 128 0.054, N = 256 0.041 (RMSE across hidden sites at each observation, averaged over observations, median over seeds). On this measure the block filter is close to the PF at N = 128.
- Hidden-site Delta/G (median over seeds) at sites at distance at least 2 from every sensor: mean-field 0.255, block 0.095, PF N = 128 0.077.

## What this does and does not show

It shows that on this small, critical-temperature Ising field with sparse noisy observations, a bootstrap PF with
exact asynchronous Glauber proposals reaches within 10% of the exact-to-prior gap at N = 128, while the two cheap
digital filters tested (mean-field, 2x2 block) do not, the block filter by a small margin on one score. It does not
show that p-bits are needed or faster: no hardware time or energy is measured, and the digital PF is the reference
the hybrid must beat in P4b. It does not cover other cheap approximations (larger blocks, loopy belief propagation,
expectation propagation), which could pass here; the registered comparators were the two named.

## Deviations and execution notes

1. One evaluation run of the registered job list, split across four machines (code/phys/h1_eval.py,
   H1_SHARD / H1_NSHARD, added after registration, commit 608e5c777). Every job has fixed seeds, so the split
   does not change results.
2. The first part of the run used multithreaded BLAS; the rest used OMP_NUM_THREADS=1 (speed). Two shards were also
   run from their ends on a second machine (environment variable H1_REVERSE=1 in code/phys/h1_eval.py, added at
   commit 7e6f15432; command: OMP_NUM_THREADS=1 H1_REVERSE=1 H1_SHARD=k H1_NSHARD=4 python3 code/phys/h1_eval.py,
   output results/phys/h1_eval_runs_shard{k}r.json); 138 jobs were computed twice and agree (merge check,
   code/phys/h1_merge.py). One job per shard file, two from the main file, were recomputed (code/phys/h1_verify_shards.py,
   results/phys/h1_verify_shards.json): largest relative difference 1.0e-14.
3. The registered text said the run takes "about 1-2 minutes per run" for the exact filter; the full run took about
   3 h of wall time (00:23 to 03:05 UTC) on four machines, including about 1 h lost to BLAS thread contention.
4. The analysis was run once after all 888 jobs were present.
