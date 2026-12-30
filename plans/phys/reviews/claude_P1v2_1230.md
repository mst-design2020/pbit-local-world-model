# Separate Claude, round 3 on P1 v2 — verdict: proceed after fixes
1. tau_mix with observations on is circular (fast chip follows world, autocorrelation ~tau_w). Primary = relaxation with observations off or frozen bias (generator spectrum).
2. KT readout with n=W/tau_mix builds collapse in (pull to uniform depends on tau_obs/tau_mix = function of Pi1). Use fixed pseudo-count or shrink to prior independent of tau_mix.
3. Infinite-speed limit must include the W-window average; define EXPF_tw with same window. Compute it first: if its Delta/G > 0.1 in R_sparse, S1 fires by construction. S3 can only fire against PRIOR×LAST; state it.
4. H1 can barely fail: on one-hot states B adds nothing, A only via off-one-hot mass; KL<=0.05 pins beta_c, tau_mix varies along one axis. Comparison model needs landscape covariates (barrier height, eigenvalue gap). Scale KL threshold to G (e.g. 0.1·eps·G).
5. m averaged over saturated ends is trivial; score in transition band or as tolerance on shift of log Pi1*.
Verdict: proceed after these fixes.
