# Request for critical review: P1b stage A result (2026-12-30)

Author: Masaya Kato (independent researcher). Prepared with Claude. You reviewed the plan (P1b v2.1). Stage A has been run once on fresh landscapes, with the readout frozen before the run. The stop rule fired. Please answer in English, under 200 words: (1) is the "bias" label and the stop justified by these numbers, or is there a likely bug or unfair setting (code is in the repository: code/phys/p1b.py)? (2) Is the reading (the gap is the finite correction pulse, not ensemble size or missing weights) supported? (3) Which single next step is most worth it, or should the line end? One verdict: "accept the result as is", "accept after these fixes: ..." or "do not accept because ...".

---

# P1b stage A result (2026-12-30): stop rule T1 fired, label "bias"

Plan: `plans/phys/PLAN_P1b_v2_1.md` (§8–9, run settings §9.8 frozen in 0638aa564; readout frozen in 0d8fd768a before the evaluation run). Code `code/phys/p1b.py`, `p1b_select.py`, `p1b_eval.py`, `p1b_analyze.py`; data `results/phys/p1b_select.json`, `p1b_frozen.json`, `p1b_eval.json`, `p1b_summary.json`. One evaluation run, one analysis run. Medians of Δ/G over fresh landscapes 13–36 (24), 1000 observations, first 100 dropped. Δ/G = (loss − CEIL_M)/(FLOOR − CEIL_M); 0 = exact Bayes filter, 1 = prior.

## Selection (landscapes 1–6, κ = 1, N = 64)
Frozen: readout R2 (window occupancy), W = τ_obs/4, λ = 10⁻², δ = 0.6 τ_obs (median 0.40). δ is at the top of the allowed grid (δ < τ_obs by §9.1). The ideal readout R3 at N = 64 was ≥ 0.27 for every δ.

## T1 (primary regime: 10 observations per τ_w, σ = 0.1)
| N | A1′ frozen readout | A1′ R3 (ideal) | A1 R3 | A2 R3 |
|---|---|---|---|---|
| 1 | 3.64 | 1.40 | 0.76 | 0.71 |
| 8 | 0.97 | 0.43 | 0.12 | 0.10 |
| 16 | 0.63 | 0.33 | 0.06 | 0.05 |
| 64 | 0.41 | 0.28 | 0.03 | 0.01 |
| 128 | 0.33 | 0.26 | 0.03 | 0.006 |
| N → ∞ | 0.29 | 0.25 | 0.02 | 0 |

A1′ never reaches ε = 0.1 (N* > 128). **T1 fires. Label "bias"**: the N → ∞ limit of A1′ with the frozen readout is 0.29 > ε, so more members cannot fix it. Secondary regime (3 per τ_w): A1′ N → ∞ 0.48, same conclusion.

## What the numbers say (descriptive)
- The cost is in the finite pulse, not in the missing weights. A1 (the idealised local step, no weights, no communication) has N → ∞ bias 0.02 and reaches 0.1 at N ≈ 16 with R3; A2 (particle filter with weights and resampling) at N ≈ 8. Filtering-performance discrepancy A1′ − A1 at N → ∞: 0.27.
- Direct kernel error (§9.7): mean TV between the finite pulse and the exact local conditional of the same length is 0.07 at κ = 1; small per step, but it compounds over observations.
- Speed mismatch κ at N = 64 (frozen readout / N → ∞ / pulse saturation κδ/τ_mix / kernel TV): κ = 1/4: 0.98 / 0.73 / 0.015 / 0.12; κ = 1: 0.41 / 0.29 / 0.06 / 0.07; κ = 2: 0.26 / 0.21 / 0.12 / 0.05; κ = 4: 0.24 / 0.20 / 0.23 / 0.05; κ = 16: 0.32 / 0.31 / 0.93 / 0.02. The best κ is 2–4, i.e. a faster member does better because its pulse relaxes further; no κ reaches 0.1, so the T2 band is empty. With the pulse kept at κ = 1 speed, the best is κ = 2 (0.36). Untuned R1 (λ = 10⁻³) is ≥ 0.96 at every κ.
- Barrier mismatch β at κ = 1, N = 64: 0.49 / 0.37 / 0.41 / 0.44 / 0.56 for β = 0.5 … 1.5 (N → ∞: 0.39 / 0.30 / 0.29 / 0.34 / 0.42).

## Reading
A chip-like ensemble whose members relax under the observation for a short pulse and otherwise run freely, without weights or communication, is biased by about 0.3 of the gap at any size in this world. The same members with an exact local correction step would be enough with tens of members. So the open question is not "how many chips" but "how can a physical member make a correction step that is close to K(x,·)p(y|·)". A longer pulse does not help: the pulse relaxes towards ∝ e^{−βF}p(y|·), which erases the prediction (as δ grows the member approaches PRIOR×LAST, 0.64). δ = 0.6 τ_obs is the top of the grid but not a binding limit (post hoc, separate Claude, landscape 13 at N → ∞, R1/R2: δ = 0.2–0.6 τ_obs 0.19/0.23, 0.9 0.30/0.32, 1.5 0.47/0.44, 5 0.70/0.58). Post hoc too: a tempered pulse (p(y|·)^α, α = 0.1–0.5) was worse on landscapes 13 and 14. Not tested and not claimed: members that keep their pre-pulse state (short pulse plus memory), or weak coupling between members. Limits: one world family, M = 32, two regimes, medians only.

The line stops here as pre-registered in the plan (no p-bit chip is built for P1b stage B).
