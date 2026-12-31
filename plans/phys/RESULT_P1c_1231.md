# P1c result (2026-12-31): stop rule T1c fired, label "readout"; the population-level correction works, the finite-N chip readout does not

Plan `plans/phys/PLAN_P1c_v1.md` v1.3 (frozen c13d7f3ed after two review rounds); readout frozen on landscapes 7–12 before the run (R2, W = τ_obs/4, λ = 10⁻², `results/phys/p1c_frozen.json`). One evaluation run on fresh landscapes 37–60 (24), 1000 observations, first 100 dropped; one analysis run (`code/phys/p1c_analyze.py`, output `results/phys/p1c_analyze_output.txt`, summary `p1c_summary.json`). Medians of Δ/G (0 = exact filter, 1 = prior).

## Primary regime (10 observations per τ_w, σ = 0.1), fast pulse, κ = 1
| | N = 8 | 16 | 64 | 128 | N → ∞ (frozen R2) | N → ∞ (population) | R3 at N = 64 |
|---|---|---|---|---|---|---|---|
| C2 (local coupling), L = τ_obs | 0.68 | 0.38 | 0.20 | 0.16 | 0.113 | 0.059 | 0.075 |
| C2, L = 3τ_obs | 0.64 | 0.37 | 0.17 | 0.13 | 0.101 | 0.041 | 0.045 |
| C1 (exact propagator), L = 3τ_obs | 0.65 | 0.37 | 0.16 | 0.12 | 0.079 | 0.018 | 0.035 |
| A1 (exact local step, ideal) R3 | 0.09 | 0.06 | 0.023 | 0.023 | — | 0.016 | — |
| A2 (particle filter) R3 | 0.07 | 0.04 | 0.009 | 0.004 | — | 0 | — |

**T1c fires**: no L ≤ 3τ_obs gives C2 ≤ 0.1 at N = 64 with the frozen readout (best 0.17). **Label: depends on which readout the N → ∞ test uses, which §10.5 did not fix.** The analysis code applied the frozen readout (R2) to C2 and the population readout to C1; with that, C2 N → ∞ is 0.101 at the best L, 0.001 above ε, and the rule returns "bias (local coupling)". With R2 for both the label is the same; with the population readout for both, C2 N → ∞ is 0.041 and the label is "readout" (R3 at N = 64: 0.045). The name "local coupling" points at the wrong cause: C2 − C1 is only 0.02, and R2 adds about 0.06 even for the exact-propagator C1 (0.079 vs 0.018). Either way T1c fires and the line stops as registered (separate Claude's review; no bug found in the R2 computation, λ makes no difference: 0.101 at 10⁻², 0.096 at 10⁻³).

## What the numbers say (descriptive)
- **The correction step now works.** At the population level (instantaneous distribution of infinitely many members) C2 reaches 0.041 and C1 0.018, against 0.25 for the P1b pulse. Error split at N → ∞, population readout: missing weights (A1) 0.016; finite pulse (C1 − A1) 0.62 / 0.29 / 0.044 / 0.002 for L = 0.1 / 0.3 / 1 / 3 τ_obs; local coupling (C2 − C1) 0.02 at L = 3τ_obs (negative at short L).
- **What is left is the readout and the ensemble size.** The frozen chip readout (each member's occupancy averaged over an exponential window) adds about 0.06 even with infinitely many members (0.101 vs 0.041), and at N = 64 it is 0.17 while the ideal mixture of propagators R3 is 0.045. So the label is formally "bias", but the bias sits in the readout's time window, not in the members. Under the label rule's own order this is reported as registered; the reading above is descriptive.
- **The pulse must be fast.** With the pulse using world time (rate s times the free run): at L = τ_obs, C2 N → ∞ is 0.50 / 0.26 / 0.16 / 0.13 for s = 1 / 3 / 10 / 30 (pulses cut by the next observation 63 / 29 / 9 / 3 %). A member must relax 10–30 times faster during correction than during free running (P4 input).
- **Speed mismatch κ** (L = τ_obs, N = 64 / N → ∞, C2): best at κ = 1–2 (0.20 / 0.11 and 0.17 / 0.13); 0.41 / 0.26 at κ = 1/2, 0.25 / 0.23 at κ = 4. No κ reaches 0.1 at N = 64, so the T2-type band is empty.
- **Barrier mismatch β** (C2, N = 64): 0.35 / 0.26 / 0.20 / 0.21 / 0.30 for β = 0.5 … 1.5.
- Secondary regime (3 per τ_w): same picture; C2 population N → ∞ 0.031, frozen readout 0.146, R3 at N = 64 0.037.
- Latch cost: observation gaps / τ_obs have quantiles 0.05 / 0.29 / 0.69 / 1.38 / 2.99 (5–95 %), so the C2 coupling 1/(4Dκτ) a chip must set at each observation spans about 60× (unmodelled control cost).

## Reading
Keeping the previous state fixes the problem P1b found: the members' population is within 0.04 of the exact filter with a local coupling a chip could build, if the correction pulse is about one observation interval of member time and 10–30 times faster than the free run. The ensemble does not yet pass because a chip-readable prediction from N members (a time-window count) is too blurred and too noisy: 0.17 at N = 64. The open question is now the readout, not the members. Limits: one world family, M = 32, medians only; C2's τ-dependent coupling and the pulse speed-up are assumed, not built.

## Reviews of this result and the label fix
All three reviewers (separate Claude, ChatGPT, Gemini) accepted the stop and found the same analysis-label bug: `p1c_analyze.py` used the population readout for C1 and the frozen R2 for C2 in the N → ∞ label tests. Fixed to use the population readout for every N → ∞ test (one line, after review; the simulation is unchanged). **Label: "readout"** (A1 0.016, C1 at L = 3τ_obs 0.018, C2 best 0.041, all ≤ ε; R3 at N = 64 0.045 ≤ ε). Conclusion narrowed (ChatGPT): population-level correction succeeds; a finite-N chip-readable readout fails; R3 is a model-based bound, so "the members work" is plausible, not proven. Gemini: the 10–30× pulse speed-up and the ~60× range of the latch coupling are unsolved hardware costs, not only the readout. Next step agreed by all three: one pre-registered plan for a chip-readable readout on unused landscapes, no hardware yet. Records: `plans/phys/reviews/chatgpt_gemini_P1b_v1_1230.md`.
