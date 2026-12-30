# T2a evaluation results — review request (2026-12-30)

Registration: osf.io/9ehyd (plan v1.3.1, code frozen 4969de866; kappa 8, calibration 1.2308 + 0.9777 log rho_hat).
Evaluation: 9216 runs (seeds 2601-2792 x 8 rho x 6 arms), 0 failures, no replacement seeds, 4 shards (attempts_shard0..3.log).
Analysis run once: `analyze_t2.py 192 2601 20000 20270201` -> results/dw/t2/summary.json (data commit 4fc33bf2d; code/ identical to 4969de866). Japanese results note: plans/dw/t2/結果_T2a評価_1230.md.

## Primary (registered)
G = E-tab / E-b* = 0.962, 95% CI [0.948, 0.977] -> supported (97.5th percentile below 1).
The smallest effect of interest 0.95 lies inside the interval, so a gain larger than 5% is not claimed.
Per rho (descriptive, no multiplicity control): 1.064 [1.017,1.112] (0.001), 0.966 [0.917,1.016] (0.002), 0.997 [0.955,1.041] (0.003), 0.983 [0.957,1.010] (0.01), 0.955 [0.930,0.982] (0.03), 0.924 [0.902,0.947] (0.05), 0.928 [0.907,0.949] (0.1), 0.892 [0.874,0.910] (0.3). All ratios are regret ratios: below 1 = lower regret (better) than the reference arm, above 1 = worse. Intervals exclude 1 below it only at rho 0.03 and above; at 0.002-0.01 there is no clear gain (intervals include 1); at 0.001 a loss. G weights the 8 rho values equally, so "about 4%" is a grid-dependent average.

## Descriptive (not used for the judgement)
- Cost of estimation (above 1 = the estimated-rho arm has higher regret than the true-rho arm): E-tab / T-tab 1.264 [1.228,1.304] (1.62 at rho 0.001 down to 0.995 at 0.3). E-b* / T-b* 1.151. E-tab / T-b* 1.107.
- Replication: T-tab / T-b* 0.876 [0.850,0.903] (EX2: 0.903).
- Ratios across arms (not an exact decomposition): E-pred/T-tab / E-b* 0.983 [0.967,0.999]; E-tab / E-pred/T-tab 0.979 [0.968,0.991].
- S-tab / E-tab 1.047 [1.034,1.062] (first half 1.066, second half 1.022).
- Estimator (day 300 median |log error|, coverage from day 300, wrong-table share): rho 0.001: 1.23, 1.00, 1.00 (always b=8 instead of 4); others 0.34-0.75, 0.86-1.00, 0.23-0.62. Same pattern as stage 0. Estimator time 0.23 s per run.
- S-tab / E-tab was expected to differ early and at slow rho: early yes (first half 1.066); at slow rho not especially (1.038 at 0.001, interval includes 1).
- Mechanism caveats: at rho 0.001, E-pred/T-tab / E-b* is 1.150, so even the true-rho entry loses under the estimated belief; the slow-rho loss is not explained by the wrong lookup alone. At rho 0.01 the true-rho entry equals b* (ratio exactly 1.0), so E-tab's 0.983 there comes from entries other than the true-rho one. The gain is not shown to come from picking the right b for the true rho.
- Observation bias (registered descriptive; deviation: the frozen analyze_t2.py did not compute it although its docstring says so; computed afterwards with the stage-0 method in code/dw/t2_eval_obsbias_posthoc.py -> results/dw/t2/eval_obsbias_posthoc.json, labelled post hoc; it only reads the per-edge sums dsum/dcnt/nobs already stored by the frozen runs, no run was changed or re-run; the deviation is recorded here and will be listed as a deviation in the final write-up, the OSF registration itself is not edited). Metric: for each edge-day, the log loss of the edge's true state under the day-t belief (before day t's observations) minus the log loss of the prior-only marginal q; E-b* and E-tab pooled, by difficulty quartile; edge-days split by whether the edge was observed on the previous day. Result: negative for edge-days observed the day before (-0.03 to -0.58) and for edge-days not observed the day before (-0.01 to -0.25; this group includes edges observed on earlier days) in all quartiles at every rho. The second group can improve through the edge's own older, decaying observations and through J from observed neighbours; these two sources are not separated here. Separately, about 58-63 of 112 edges are never observed in a run (not the scored group). Same pattern as stage 0.
- Zero-regret runs: E-tab 1, E-b* 2, E-pred/T-tab 0, S-tab 1, T-tab 1, T-b* 8.
- Shard 3 ran from a separate worktree (/tmp/wt3, same commit); the separate reviewer re-ran 4 jobs (3 from shard 3, 1 from shard 0) with the frozen code and got bit-identical Rmean, R2, b and median.

## Our reading (please check for overclaiming)
- Claim: in this 8x8 grid world with the frozen estimator and table, estimating rho and looking up b gives a small average gain (about 4%; geometric mean with equal weight on the 8 pre-set rho values, so grid-dependent) over fixed b* under the same estimated belief. Descriptive pattern only: the per-rho intervals lie below 1 only at rho 0.03 and above, and there is a loss at 0.001.
- Not claimed: a gain above 5%, a gain at slow change, a calibrated posterior, other grid sizes. The table and calibration were made at the same rho values used in evaluation, and the estimator's prior range was built from the evaluation rho set (both favourable).
- The cost of estimation is large (26% worse than knowing rho), but it is not shown that better estimation alone would close this gap: even the true-rho entry loses at rho 0.001 under the estimated belief, so the table and the belief's error structure may also contribute.
- Next per plan: the interpolated-table arm on seeds 2601-2648 (descriptive). The 16x16 follow-up stays a candidate since the primary is supported; per plan its first step is the true-rho T-tab / T-b* at 16x16, under a separate registration.

Question: is this report accurate and free of overclaiming? Answer "proceed" (report can stand) or "fix first" with numbered required fixes.
