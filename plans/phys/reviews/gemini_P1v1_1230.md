# Gemini round 2 on P1 v1 — verdict: proceed after fixes
- Non-collapse can fail trivially: tau_mix measured without observations misestimates mixing under observation clamping; A can freeze transitions at low T.
- Observation bias decay undefined (never decays -> saturates; decay term = timescale knob).
- Lock m and eps before seeing pilot Delta/G curves.
- W per config is a hidden DoF that can fake collapse; fix W by a single rule (e.g. W=0 or fixed fraction of tau_obs) or report sensitivity without per-config tuning.
- U in h_i plus one-hot/neighbour bakes in 1D topology; MIS only tests amplitude, not structural/encoding mismatch.
- Add exact HMM on the same M cells (discretisation vs sampling loss). INDEP is a sanity check, not a competitor; RESTART needs matched total flips.
- §7: throughput/latency feasibility table only, no energy claims.
- Verdict: proceed after fixes: lock m, eps; specify bias decay law; single W rule; add M-cell exact baseline.
