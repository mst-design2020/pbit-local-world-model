# Request for critical review: P1b plan v1 (2026-12-30)

Author: Masaya Kato (independent researcher). Prepared with Claude. Sent separately to ChatGPT, Gemini, Grok and a separate Claude instance. This follows your review of the P1 pilot (S1 fired; you accepted the stop and asked for a software floor first). P1 pilot report: https://github.com/mst-design2020/pbit-local-world-model/blob/claude/project-thread-w2pgdo/plans/phys/PILOT_P1_report_1230.md

**Please be critical. Answer in English, under 300 words:** (1) Does stage A test the right thing before building chips? (2) Is stop rule T1 (N > 64 at κ = 1) sensible? (3) Is the κ-tolerance question meaningful given that κ = 1 is optimal by construction? (4) Missing prior work? End with one verdict: "proceed as is", "proceed after these fixes: ...", or "do not proceed because ...".

---

# P1b plan v1: an ensemble of samplers whose own dynamics do the prediction (2026-12-30)

Status: plan only, nothing run. Follows the P1 pilot (`plans/phys/PILOT_P1_report_1230.md`), where the S1 pre-check fired: a chip that receives observations as decaying biases has no prediction step and, even at infinite speed, is worse than the prior. All three reviewers accepted the stop and asked for a software floor before any new chip design (`plans/phys/reviews/claude_pilot_1230.md`, `chatgpt_gemini_pilot_1230.md`). The author chose this route.

## 1. Question
If each sampler's free-running dynamics stands in for the world's dynamics (the prediction step) and an observation only nudges it (the correction step), can an ensemble of N independent samplers track the hidden state within ε of the Bayes filter? How large must N be, and how far may the samplers' speed differ from the world's before the error exceeds ε?

The second part is the design rule: the tolerated speed mismatch κ (sampler relaxation rate / world relaxation rate). With the correct model, the optimum at κ = 1 is expected by construction; what is measured is the width of the tolerance band and the N needed, not the existence of an optimum.

## 2. Prior work (closest)
- Legenstein & Maass 2014, PLoS Comput Biol 10:e1003859: ensembles of stochastic spiking neurons approximate optimal filtering in a changing environment; each neuron's sampling dynamics carries the prediction. Closest in idea; neural, not p-bit, and without a measured speed-mismatch tolerance.
- Kutschireiter et al. 2017 (arXiv:1508.06818, Sci Rep): neural particle filter without weights; independent particles with an observation-driven drift. Our stage A1 is its discrete-state analogue.
- Standard particle filters with optimal proposal (Doucet & Johansen tutorial) as the reference for A2.
- p-bit / sMTJ hardware: Bayesian inference demonstrations are static (e.g. Wanless et al. 2026, arXiv:2611.14782; on-chip p-bit core with sMTJs and MoS2 transistors, Nat Commun 2024, doi:10.1038/s41467-024-48152-0). We found no p-bit work on filtering a moving hidden state. Search not exhaustive.

## 3. World, regimes, ceiling (unchanged from P1 code)
World, coarse model (M = 32), CEIL_M, FLOOR, PRIOR×LAST, λ = 10⁻³ (with 10⁻² and 10⁻⁴), loss at observation times before use: as in `code/phys/p1world.py`. Primary regime: 10 observations per τ_w, σ_obs = 0.1 (from the pilot grid: G ≈ 0.6 nats; PRIOR×LAST ≈ 0.58, so the filter is clearly better than following the last observation). Secondary: 3 per τ_w, σ_obs = 0.1. Landscapes 1–12 (development) for stage A.

## 4. Stage A: ideal ensembles on the M-cell model (no p-bits)
Members hold one cell each; readout q = histogram of the N members at the observation time, smoothed with λ.
- A1 (independent, no weights, physically local): between observations each member moves by the M-cell world generator run at speed κ, i.e. one draw from K_{κΔt}(x, ·); at an observation it is redrawn from ∝ K_{κΔt}(x, ·)·p(y | ·) (propagation and correction in one local step; no communication between members).
- A2 (reference): bootstrap and optimal-proposal particle filters with weights and resampling at κ = 1 (needs communication between members).
- Grid: N ∈ {1, 2, 4, 8, 16, 32, 64, 128}; κ ∈ {1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8, 16}.
- Simple fixes of the P1 design, as asked by reviewers: EXPF with τ_b down to 0.001 τ_w and an evidence gain g ∈ {0.03, 0.1, 0.3, 1}; reported to close the pilot.

Outcomes: Δ/G per (N, κ, landscape, regime); N*(κ) = smallest N with median Δ/G ≤ ε = 0.1; tolerance band of κ at N = 64.

Stop rule T1 (frozen now): if A1 at κ = 1 needs N > 64 to reach median Δ/G ≤ 0.1 in the primary regime, independent ensembles are not enough; the line stops before any p-bit chip is built, and the sentence is written.
Rule T2 (descriptive): the band of κ with Δ/G ≤ 0.1 at N = 64 is reported; if it is narrower than [1/2, 2], the design rule is "the device speed must be tuned to the world within a factor of two", which makes the self-tuning of P2 necessary rather than optional.

## 5. Stage B (only if T1 does not fire): N p-bit chips
Each chip as in P1 (one-hot penalty A, neighbour coupling B, bias −F), with B large enough that the active site moves by local hops (the pilot showed λ₃/λ₂ ≈ 1, i.e. non-local jumps, for B ≤ 4). Between observations a chip runs freely; at an observation the bias p(y | ·) is applied as a short pulse. The chip's effective one-hot generator (from the censored ≤2-bit generator) is compared with the world's coarse generator; κ is measured as the ratio of their λ₂. A separate plan for stage B, with its own review and OSF registration, is written after stage A.

## 6. Hand-set values (listed as required)
M, world parameters, regimes, ε = 0.1, λ values, N grid, κ grid, N_max = 64 in T1, landscapes, seeds. Nothing is tuned on evaluation data; stage A uses development landscapes only and is a feasibility check with a frozen stop rule (frozen by this commit, before running).

## 7. Risks stated in advance
- A1 at κ = 1 is a discrete-state optimal-proposal ensemble without weights; without resampling, members do not concentrate on likely paths, so N* may be large.
- The one-step correction assumes the pulse samples from K·p(y | ·); a real chip's pulse will only approximate it. Stage B measures that gap.
