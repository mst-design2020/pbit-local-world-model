# Gemini round 3 on P1 v2 — verdict: proceed after fixes
1. tau_b = tau_w leaks a timescale; decouple in primary or test per regime with fixed tau_b.
2. KT with n=W/tau_mix: when tau_mix>W prior smoothing dominates -> fake collapse on floor. Use fixed observation counts.
3. Model asymmetry: Pi1 model smooth only vs full model with pairwise interactions -> H1 can fail by capacity mismatch; match interaction order. "Both must pass" across two hold-outs inflates false negatives.
CEIL_M, admissibility, EXPF_opt, matched budgets, feasibility-only §7 are sound.
