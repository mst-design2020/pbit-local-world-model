# P1b plan v2.1: an ensemble of samplers whose own dynamics do the prediction (2026-12-30)

Status: plan only, nothing run. v2 adds §8 (round-1 review fixes), which overrides §4 where they differ; v2.1 adds §9 (round-2 fixes), which overrides §8. Follows the P1 pilot (`plans/phys/PILOT_P1_report_1230.md`), where the S1 pre-check fired: a chip that receives observations as decaying biases has no prediction step and, even at infinite speed, is worse than the prior. All three reviewers accepted the stop and asked for a software floor before any new chip design (`plans/phys/reviews/claude_pilot_1230.md`, `chatgpt_gemini_pilot_1230.md`). The author chose this route.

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

## 8. v2 changes after review (overrides §4 and §6 where they differ)

**8.1 Bias and variance separated (ChatGPT, Claude).** A1 applies the local proposal K(x,·)p(y|·) to each member without reweighting by Z(x) = Σ K(x,x′)p(y|x′), so it is biased even as N → ∞; it is a population without communication, not a Bayes filter. For every variant the N → ∞ limit is computed exactly by propagating the population distribution (no sampling); its Δ/G is the architecture bias. Finite-N runs give the sampling part. A failure of T1 is reported as "bias" if the N → ∞ limit is already above ε, otherwise as "ensemble size" (Gemini).

**8.2 Chip-like variant A1′ (Claude, Gemini).** Each member runs freely with K_{κΔt} between observations; at an observation it relaxes for a pulse of length δ (in world time, scaled by κ) under the energy F − log p(y|·) starting from its current cell, i.e. one draw from exp(κδ·Q_y)(x,·), Q_y the M-cell reversible generator for that energy; then the pulse ends. No memory of the previous state, no communication. T1 is applied to A1′; A1 is reported as the idealised local proposal.

**8.3 Readout frozen before T1 (Claude).** Candidates a chip can produce: R1, histogram of the N members at the observation time; R2, each member's time-averaged one-hot occupancy over an exponential window W ∈ {τ_obs/8, τ_obs/4, τ_obs/2, τ_obs}, averaged over members. R3, the mixture of predictive kernels mean_i K(x_i,·), is reported as an ideal bound only and is not eligible for T1. Readout, W, λ ∈ {10⁻², 10⁻³, 10⁻⁴} and δ ∈ {0.003, 0.01, 0.03, 0.1, 0.3}·τ_w are chosen on landscapes 1–6 at κ = 1, N = 64 (lowest median Δ/G), then frozen.

**8.4 Fresh landscapes for T1 and T2 (Gemini).** T1 and T2 are judged on landscapes 13–36 (not used before), seeds frozen by this commit. Landscapes 7–12 are not used in stage A.

**8.5 Reference at matched size (Gemini, ChatGPT).** A2 (optimal-proposal particle filter with weights and resampling, κ = 1 and the κ grid) is run at the same N on the same landscapes; the κ band of A1′ is reported next to A2's, so the cost of having no communication is visible.

**8.6 Barrier mismatch (Claude).** Besides the speed mismatch κ, the members' energy β·F with β ∈ {0.5, 0.75, 1, 1.25, 1.5} at κ = 1 (devices change barrier heights, not only speed). Descriptive.

**8.7 EXPF closure kept separate (Gemini, ChatGPT).** The widened EXPF grid (τ_b down to 0.001 τ_w, gain g) is run on the pilot's landscapes 1–12 and reported in the pilot report as an addendum, not next to T1.

**8.8 Prior work added.** Feedback particle filter (Yang, Mehta & Meyn 2013), nudging and implicit particle filters (van Leeuwen), Savin & Denève 2014 (NeurIPS), ensemble Kalman filter (Evensen), interacting particle systems / Fleming–Viot, auxiliary and local-proposal SMC. These either need weights or interaction between members, or assume linear-Gaussian structure; A1′ uses neither.

## 9. v2.1 changes after round 2 (overrides §8 where they differ)

**9.1 Pulse timing (Claude).** The pulse uses world time: it starts at the observation t_k and lasts δ; the member then runs freely until the next observation. If the next observation comes before the pulse ends, the pulse ends there. δ ∈ {0.03, 0.1, 0.3, 0.6}·τ_obs (always shorter than the mean interval). R2's window counts occupancy during the pulse too (a chip's counter would). Code: `code/phys/p1b.py`.

**9.2 How κ acts on the pulse (Gemini).** κ scales the member's whole generator, pulse included (one device has one speed), so a fast device also relaxes further during the pulse. Secondary: the κ band is also reported with the pulse kept at κ = 1 speed (only the free run mismatched).

**9.3 Finite pulse is an approximation (ChatGPT).** The pulse relaxes towards ∝ e^{−βF}p(y|·) from the member's current cell; it is not exact sampling from K(x,·)p(y|·)/Z(x). Its approximation error is reported as the difference between the N → ∞ Δ/G of A1′ and of A1 (both exact).

**9.4 Three failure labels (Claude).** If T1 fires: "bias" if A1′'s N → ∞ Δ/G > ε; else "readout" if R3 at N = 64 reaches ε but the frozen chip readout (R1 or R2) does not; else "ensemble size".

**9.5 Untuned cross-check (Gemini).** T2's κ band is reported twice: with the frozen readout and with the untuned R1, λ = 10⁻³.

**9.6 Disclosure.** Before this version, the code was smoke-tested on landscapes 1–2 (500 observations; values seen: A1′ N → ∞ Δ/G fell from about 0.8 to 0.3 as δ rose from 0.03 to 0.3 τ_obs; R1 at N = 64 was far worse than R2/R3). Landscapes 1–2 are inside the selection set 1–6; T1 and T2 use 13–36 only.

**9.7 Round-3 additions (all three "proceed after these fixes"; reporting only, nothing in T1 changes).**
- Claude (code check): R3 now uses each member's cell at the last observation pushed through the pulse generator for the pulse part and the free generator after it (before, it skipped the pulse, so finite-N R3 never saw the latest observation). The N → ∞ R2 is a trapezoid sum with W/32 sub-steps: numerical, not exact; stated as such.
- ChatGPT: the A1′ − A1 difference of N → ∞ Δ/G is labelled "filtering-performance discrepancy". A direct kernel error is reported too: at each observation, Σ_x p(x)·TV(exp(κδQ_y)(x,·), exp(κδQ)(x,·)p(y|·)/Z_δ(x)), p the N → ∞ A1′ population before the observation, averaged over observations.
- Gemini: the pulse-saturation ratio κδ/τ_mix (τ_mix = 1/λ₂ of the member's free generator) is reported next to every κ band.

**9.8 Run settings (frozen by this commit).** 1000 observations per run, first 100 discarded; world simulation seed 1000 + landscape (as in the P1 pre-check); ensemble seed 5000 + landscape. Stage A selection: script `code/phys/p1b_select.py` on landscapes 1–6; T1/T2: `code/phys/p1b_eval.py` on 13–36, N grid at κ = 1, κ grid at N = 64, each also at N → ∞.
