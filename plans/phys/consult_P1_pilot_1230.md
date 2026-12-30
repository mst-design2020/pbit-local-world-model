# Request for critical review: P1 pilot result (2026-12-30)

Author: Masaya Kato (independent researcher). Prepared with Claude. Sent separately to ChatGPT, Gemini, Grok and a separate Claude instance. You approved P1 plan v2.4/v2.5 for a pilot. The pilot's first step (the S1 pre-check you asked for) fired. Report below.

**Please be critical. Answer in English, under 250 words:** (1) Is the reading correct, or could this be an artefact of our implementation or of our choice of world/regimes? (2) Is stopping P1 as designed the right call? (3) Is the proposed redesign (transition model encoded in a (previous, current) energy) the right single next step, or is there a better one? End with one verdict: "accept the stop and the redesign", "accept the stop, different next step: ...", or "do not accept the stop because ...".

---

# P1 pilot report: the S1 pre-check fires (2026-12-30)

Plan: `plans/phys/PLAN_P1_v2_5.md`. Development landscapes 1–12 only; no evaluation seeds used; nothing registered.
Code: `code/phys/p1world.py` (world, exact filters, EXPF), `p1chip.py` (chip, rejection-free continuous-time heat bath), `p1gen.py` (censored generator), `p1_precheck.py`, `p1_chipdiag.py`. Results: `results/phys/p1_precheck.json`, `p1_chipdiag.txt`.

## Setup as implemented
- World: 256-cell reversible nearest-neighbour chain on [0,1] (overdamped diffusion, D = T_w = 1, reflecting ends), U = sum of 3 Gaussian wells (depth U(1,3), width 0.05, centres U(0.1,0.9)). Coarse model: M = 32 cells with coarse free energy F. τ_w = exact integrated autocorrelation time of the coarse cell index. Observations at Poisson times, y = x + N(0, σ_obs²). Loss: −log q(true coarse cell) at each observation time before using it; first 100 of 1000 observations dropped; λ = 10⁻³ unless stated.
- Numerical check: |CEIL_F − CEIL_M| ≤ 0.006 nats in every run, so the M-cell ceiling loses almost nothing.

## Result 1: S1 pre-check (plan 12.3)
EXPF_τw is the chip's infinite-speed limit: q ∝ exp(−F + Σ_k ℓ(y_k) e^{−(t−t_k)/τ_b}) with τ_b = τ_w, through the readout window W = τ_obs. Δ/G over 12 landscapes, for a grid of observation regimes (R_sparse was to be chosen from this grid):

| obs per τ_w | σ_obs | G (nats) | PRIOR×LAST | EXPF_τw, median [min, max] | best tuned EXPF (τ_b/τ_w) |
|---|---|---|---|---|---|
| 1 | 0.031 | 0.22 | 14.20 | 8.29 [5.09, 16.85] | 0.63 (0.1) |
| 1 | 0.100 | 0.19 | 7.42 | 2.99 [1.87, 5.57] | 0.62 (0.1) |
| 3 | 0.031 | 0.44 | 5.71 | 8.87 [6.46, 80.97] | 0.54 (0.03) |
| 3 | 0.100 | 0.38 | 2.01 | 4.50 [2.81, 14.05] | 0.40 (0.1) |
| 10 | 0.031 | 0.73 | 2.50 | 7.76 [6.44, 67.88] | 0.39 (0.03) |
| 10 | 0.100 | 0.60 | 0.58 | 5.86 [4.04, 24.47] | 0.39 (0.1) |
| 30 | 0.031 | 0.95 | 1.25 | 7.41 [5.51, 102.46] | 0.29 (0.01) |
| 30 | 0.100 | 0.77 | 0.32 | 6.14 [4.25, 75.96] | 0.18 (0.03) |
| 100 | 0.031 | 1.22 | 0.46 | 6.09 [4.94, 84.67] | 0.31 (0.01) |
| 100 | 0.100 | 0.95 | 0.25 | 7.36 [4.82, 149.41] | 0.17 (0.01) |

EXPF_τw is **worse than the prior** (Δ/G between 3 and 9 at the median) in every regime, at λ = 10⁻², 10⁻³ and 10⁻⁴. Even the same form with τ_b tuned on these landscapes (EXPF_opt) never reaches ε = 0.1 (best median 0.17, at 100 observations per τ_w where PRIOR×LAST is already 0.25). By plan 12.3, S1 fires by construction and the chip is not run in the main design.

## Result 2: diagnostic chip runs (descriptive, outside the plan's main design)
To check the plan's assumption that a finite-speed chip cannot beat its infinite-speed limit, the chip was run on landscapes 1–2 (10 observations per τ_w, σ_obs = 0.1), three (A, B) settings, Π1 = 0.01 to 10:
- With τ_b = τ_w: Δ/G 6 to 13, rising with Π1; always worse than EXPF_τw (5.5, 6.6).
- With τ_b = 0.03 τ_w: Δ/G falls towards EXPF (0.38) as Π1 decreases (best 0.42 at Π1 = 0.01) and rises steeply with Π1.
So faster is monotonically better and the infinite-speed limit is the floor of the chip's error, as the plan assumed. No sign of an optimum at matched timescales.
- Side finding: with B ≤ 4, λ₃/λ₂ ≈ 1 and τ_mix barely depends on B: the chip relaxes by non-local jumps through non-adjacent two-bit states, not by moving locally. Locality needs B close to A (A12 B9: λ₃/λ₂ 2.4–3.7, but off-one-hot mass 0.08–0.13, above the 0.05 limit).

## Reading
The continuously running chip with observations as decaying biases has no prediction step: old evidence is kept at a weight set by τ_b, whatever the particle has done since. The world has two timescales: fast motion inside a well, slow hopping between wells. τ_w measures the slow one; evidence goes stale on the fast one. With τ_b = τ_w the chip keeps stale evidence and becomes confidently wrong; with short τ_b it forgets too quickly. No single τ_b reaches the Bayes filter. This is a property of the design, not of the chip's speed.

## What we propose (for review)
P1 as designed stops (S1). Proposed redesign before any further run: give the chip a prediction step by encoding the transition model in the energy, as in the original map (energy on (previous, current) pairs, a conditional Boltzmann machine: a "previous" layer holding the last state sample and a "current" layer coupled to it with the transition kernel over the observation interval), so that its relaxation between observations does the propagation. The question of P1 (does excess loss collapse on Π1, and where is Π1*) stays the same.
