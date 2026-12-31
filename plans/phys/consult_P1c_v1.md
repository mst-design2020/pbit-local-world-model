# Request for critical review: P1c plan v1.2 (2026-12-30)

Author: Masaya Kato (independent researcher). Prepared with Claude. You accepted the P1b result (stop, "bias" of the finite pulse). This is the one follow-up: members keep their previous state and the pulse relaxes under the pair energy. Please answer in English, under 250 words: (1) does the design test the right thing with one knob (pulse length L)? (2) is the "fast pulse takes no world time" assumption acceptable if the needed speed-up is reported, or does it hide the problem? (3) is the stop rule T1c sensible? (4) missing prior work? v1.1 already applies a first review by a separate Claude (§9: the buildable C2 is the test, pulse rate swept). One verdict: "proceed as is", "proceed after these fixes: ..." or "do not proceed because ...".

---

# P1c plan v1.2: members that keep their previous state (2026-12-30)

Status: plan only. Follows P1b stage A (`plans/phys/RESULT_P1b_stageA_1230.md`): a free-running member corrected by a short pulse under βF − log p(y|·) is biased at any ensemble size (N → ∞ Δ/G 0.29), because the pulse pulls the member towards π·p(y|·) and erases the prediction; the same members with the exact local step (A1: draw from K(x,·)p(y|·)/Z(x), no weights, no communication) reach ε = 0.1 with about 16 members. All reviewers accepted the stop; two suggested this next step (a member that keeps its pre-pulse state). The author agreed to continue with one change.

## 1. Question (one)
If each member keeps a copy of its previous state (a latch) and its correction pulse relaxes under the pair energy of "previous state → current state" plus the observation, how long must the pulse be (in the member's own time) for an ensemble of N ≤ 64 members to come within ε = 0.1 of the exact filter? The one knob is the pulse length L.

## 2. Members
**2.1 State.** Each member has a current cell x and a latched cell x̄ with latch time t_l. Between observations x runs freely with κ·Q_β (as in P1b).

**2.2 Correction (primary: fast pulse).** At observation k the member relaxes for member time L under the pair energy, starting from its current cell, then sets x̄ ← x, t_l ← t_k. The pulse takes no world time: it is assumed fast relative to the world (the speed this needs is reported as an outcome, §4). Two pair energies:
- C1 (exact propagator): E(x′) = −log K_τ(x̄, x′) − log p(y_k | x′), K_τ = exp(τκQ_β), τ = t_k − t_l. With L → ∞ C1 is exactly A1 of P1b (checked in code on a development landscape: 0.005 vs 0.005).
- C2 (short-time propagator, local coupling a chip could build): E(x′) = βF(x′)/2 + (x′ − x̄)²/(4Dκτ) − log p(y_k | x′). Descriptive.
Energies are shifted to minimum 0 and clipped at 30 (numerical; e^{−30} is negligible).

**2.3 Secondary (pulse uses world time).** The same pulse lasting L in world time; if the next observation comes first, the pulse is cut and the old latch is kept. Descriptive only (a development check showed it is much worse because cut pulses lose observations).

## 3. World, regimes, filters, loss
Unchanged from P1/P1b (`code/phys/p1world.py`): M = 32 coarse model of the overdamped diffusion world, CEIL_M, FLOOR, Δ/G at observation times before use, λ smoothing. Primary regime 10 observations per τ_w, σ = 0.1; secondary 3 per τ_w. 1000 observations, first 100 dropped; world seed 1000 + landscape.

## 4. Runs and outcomes
- Readouts as in P1b: R1 histogram, R2 exponential-window occupancy over W ∈ {τ_obs/8, /4, /2, 1} (free run only; the pulse takes no world time), R3 mixture of propagators from the latches (ideal bound, not eligible).
- Selection (landscapes 7–12, never used before): readout, W, λ ∈ {10⁻², 10⁻³, 10⁻⁴} at κ = 1, N = 64, L = τ_obs; lowest median Δ/G; frozen before evaluation.
- Evaluation on fresh landscapes 37–60 (24): L ∈ {0.1, 0.3, 1, 3}·τ_obs (member time at κ = 1) × N ∈ {1, 2, 4, 8, 16, 32, 64, 128}, plus N → ∞ (exact joint propagation of (x̄, x)), C1 and C2; κ grid {1/16 … 16} at N = 64, L = τ_obs; β ∈ {0.5 … 1.5}; A1 and A2 references; secondary regime for C1.
- Primary outcome: L* = the smallest L in the grid at which C1 with the frozen readout reaches median Δ/G ≤ ε at N = 64; N*(L).
- Reported for hardware (P4 input, not a claim): the pulse speed-up needed, L divided by a pulse window short relative to the world (e.g. τ_obs/10), i.e. how much faster than its free run a member must relax during correction.

## 5. Stop rule (frozen now)
T1c: if no L ≤ 3 τ_obs gives C1 median Δ/G ≤ 0.1 at N = 64 with the frozen readout in the primary regime, the line stops (labels as in P1b: "bias" if N → ∞ > ε, else "readout" if R3 reaches ε, else "ensemble size"). If T1c passes, the next step is a separate plan on what a pulse this long and fast costs in a chip (P4), not a claim of advantage.

## 6. Prior work and gap
- Resample-move / MCMC moves inside particle filters (Gilks & Berzuini 2001, JRSS-B): local MCMC steps whose invariant distribution is the target, applied after weighting and resampling. Here there are no weights or resampling; the MCMC step alone, with a finite length, is the correction.
- Optimal-proposal / local-proposal SMC (Doucet et al. 2000): C1 with L → ∞ is the optimal proposal without the Z(x) weights (A1).
- Neural sampling for filtering: Legenstein & Maass 2014 (PLoS CB), Savin & Denève 2014 (NeurIPS), Kutschireiter et al. 2017 (weightless particle filter, 1508.06818).
- p-bit Bayesian inference is static (Faria et al. 2021; Si-nanosheet p-bits 2026, Nanomaterials 16:1574); p-bit generative models over steps (2603.27996) do not filter observations online.
Gap: how long a finite, local, weight-free correction must be for an independent sampler ensemble to track a moving world, measured against the exact filter.

## 7. Hand-set values
ε = 0.1, N_max = 64, L grid, W grid, λ grid, energy clip 30, landscapes 7–12 and 37–60, 1000 observations, burn-in 100, seeds.

## 8. Disclosure
Before this plan the code (`code/phys/p1c.py`) was checked on development landscape 7 only (300 observations): C1 N → ∞ Δ/G 0.96 / 0.85 / 0.46 / 0.13 / 0.014 / 0.005 for L = 0.01 / 0.03 / 0.1 / 0.3 / 1 / 3 τ_obs; C2 levels off near 0.04; C1 at N = 64, L = 0.3 τ_obs: R2 0.16, R3 0.11. Landscape 7 is in the selection set; evaluation uses 37–60 only.

## 9. v1.1 changes after the separate Claude's review (overrides §2–7 where they differ)
**9.1 The buildable member is the test.** C1 needs the exact propagator from every cell and cannot be built; a pass on C1 only says how long the inner MCMC must run. T1c is therefore applied to **C2** (local quadratic coupling between the latch and the current cell): if no L ≤ 3 τ_obs gives C2 median Δ/G ≤ 0.1 at N = 64 with the frozen readout (primary regime), the line stops, labelled "bias" if C2's N → ∞ value is above ε. C1 is the ideal reference (its gap to C2 is the cost of the local coupling). Selection (§4) is made on C2.
**9.2 Pulse rate measured, not assumed.** §2.3 becomes a sweep of the pulse rate s (pulse runs s times faster than the free run and lasts L/s of world time, so its member time is still L; a cut pulse keeps the old latch): s ∈ {1, 3, 10, 30} and s = ∞ (§2.2), at N = 64 and N → ∞, C2 and C1, L = the frozen L* (or τ_obs if none). Reported as Δ/G against s.
**9.3 κ.** κ scales the pulse as well (one device, one speed), so a member at κ relaxes κ·L during a pulse of nominal length L; L in the grid is member time at κ = 1.
**9.4 Cost of the latch.** Reported: the distribution of τ = t_k − t_l (exponential gaps, CV ≈ 1) and of the C2 coupling strength 1/(4Dκτ) a chip would have to set at each observation.
**9.5 Prior work added.** Sequential MCMC filters without importance weights (Berzuini et al. 1997 JASA; Brockwell, Del Moral & Doucet 2010; Septier & Peters 2016), feedback particle filter (Yang, Mehta & Meyn 2013), nudging particle filters. These keep an MCMC chain over the joint (previous, current) state with exact or learned targets and run as software; none fixes a local coupling and asks how long a weight-free physical relaxation must be.
**9.6 Disclosure added.** The reviewer's check on landscape 7: C1 at L = 3 τ_obs N → ∞ 0.0012 vs A1 0.0011; C2 levels off near 0.037; C1 at N = 64, L = τ_obs: R2 0.09, R3 0.008.

## 10. v1.2 changes after ChatGPT and Gemini (round 1)
**10.1 Missing Z(x̄) weights (ChatGPT).** Correct: with the latch kept and no reweighting by Z(x̄) = Σ K_τ(x̄,x′)p(y|x′), C1 with L → ∞ is A1 of P1b, not the Bayes filter; longer pulses cannot remove this. This is by design (weights need communication between members, which this line excludes; A2 with weights is the reference). The question is not exactness but whether a weight-free design comes within ε. The cost of the missing weights is measured, not assumed: P1b gave A1's N → ∞ Δ/G = 0.022 (median, landscapes 13–36), and here C1's N → ∞ value at L = 3τ_obs is reported as "missing-weight bias". T1c judges total error against the exact filter, so this bias is included. Label rule added: if T1c fires and C1 N → ∞ > ε, the label is "bias (missing weights)"; if C1 ≤ ε but C2 N → ∞ > ε, "bias (local coupling)"; otherwise "readout" or "ensemble size" as before.
**10.2 Cut pulses and control cost (Gemini).** In the §9.2 sweep the fraction of pulses cut by the next observation is reported for each s. C2's coupling 1/(4Dκτ) must be reset at every observation from the elapsed time τ: this is an analog/digital control cost that the model does not include; stated as a limit.
**10.3 Prior work added (Gemini).** Iterated filtering (Ionides et al., IF2), SMC samplers with rejuvenation kernels (Chopin 2002; Del Moral, Doucet & Jasra 2006), annealed importance sampling (Neal 2001); thermodynamic cost of resetting a memory (Landauer) as a P4 item for the latch.
**10.4 Disclosure.** The selection step (§4/§9.1, landscapes 7–12, C2, κ = 1, N = 64, L = τ_obs) was run after round 1 and before this version; nothing in it depends on the round-1 changes. Frozen: R2, W = τ_obs/4, λ = 10⁻² (median 0.158; R3 0.038). Code `code/phys/p1c_select.py`, data `results/phys/p1c_select.json`, `p1c_frozen.json`.
