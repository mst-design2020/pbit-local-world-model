# T2a evaluation results — review request (2026-12-30)

Registration: osf.io/9ehyd (plan v1.3.1, code frozen 4969de866; kappa 8, calibration 1.2308 + 0.9777 log rho_hat).
Evaluation: 9216 runs (seeds 2601-2792 x 8 rho x 6 arms), 0 failures, no replacement seeds, 4 shards (attempts_shard0..3.log).
Analysis run once: `analyze_t2.py 192 2601 20000 20270201` -> results/dw/t2/summary.json (data commit 4fc33bf2d; code/ identical to 4969de866). Japanese results note: plans/dw/t2/結果_T2a評価_1230.md.

## Primary (registered)
G = E-tab / E-b* = 0.962, 95% CI [0.948, 0.977] -> supported (97.5th percentile below 1).
The smallest effect of interest 0.95 lies inside the interval, so a gain larger than 5% is not claimed.
Per rho (descriptive): 1.064 [1.017,1.112] (0.001), 0.966, 0.997, 0.983, 0.955, 0.924, 0.928, 0.892 [0.874,0.910] (0.3). No gain at slow rho and a loss at rho 0.001; the gain comes from faster rho.

## Descriptive (not used for the judgement)
- Cost of estimation: E-tab / T-tab 1.264 [1.228,1.304] (1.62 at rho 0.001 down to 1.00 at 0.3). E-b* / T-b* 1.151. E-tab / T-b* 1.107.
- Replication: T-tab / T-b* 0.876 [0.850,0.903] (EX2: 0.903).
- Ratios across arms (not an exact decomposition): E-pred/T-tab / E-b* 0.983 [0.967,0.999]; E-tab / E-pred/T-tab 0.979 [0.968,0.991].
- S-tab / E-tab 1.047 [1.034,1.062] (first half 1.066, second half 1.022).
- Estimator (day 300 median |log error|, coverage from day 300, wrong-table share): rho 0.001: 1.23, 1.00, 1.00 (always b=8 instead of 4); others 0.34-0.75, 0.86-1.00, 0.2-0.6. Same pattern as stage 0.
- Zero-regret runs: E-tab 1, E-b* 2, S-tab 1, T-tab 1, T-b* 8.

## Our reading (please check for overclaiming)
- Claim: in this grid world with the frozen estimator and table, estimating rho and looking up b gives a small gain (about 4%) over fixed b* under the same estimated belief; the gain comes from faster change.
- Not claimed: a gain above 5%, a gain at slow change, a calibrated posterior, other grid sizes. The table and calibration were made at the same rho values used in evaluation (favourable).
- The cost of estimation is large (26% worse than knowing rho), so better estimation has much room.
- Next per plan: the interpolated-table arm on seeds 2601-2648 (descriptive). The 16x16 follow-up stays a candidate since the primary is supported.

Question: is this report accurate and free of overclaiming? Answer "proceed" (report can stand) or "fix first" with numbered required fixes.
