# Request for critical review: P1d plan v1 (2026-12-31)

Author: Masaya Kato (independent researcher). Prepared with Claude. You accepted the P1c result (stop, label "readout") and asked for one registered plan on a chip-readable readout. Please answer in English, under 250 words: (1) is R6 (probe chains restarted from latches) a fair chip-readable readout, and is m a single clean knob? (2) is the matched-cost comparison against members-only fair? (3) is T1d sensible? (4) missing prior work? One verdict: "proceed as is", "proceed after these fixes: ..." or "do not proceed because ...".

---

# P1d plan v1: a readout a chip can produce, from the latches (2026-12-31)

Status: plan only. Follows P1c (`plans/phys/RESULT_P1c_1231.md`): with a latch and a pair-energy pulse (C2, local coupling) the members' population is within 0.04 of the exact filter, but the frozen chip readout (each member's occupancy over an exponential window) gave 0.17 at N = 64; the ideal mixture of propagators from the latches (R3) gave 0.045. All three reviewers accepted the stop with label "readout" and asked for one registered plan on a chip-readable readout, on unused landscapes, no hardware.

## 1. Question (one)
Can N members plus m free-running probe chains per member, restarted from that member's latch at each observation, give a prediction within ε = 0.1 of the exact filter at N ≤ 64, m ≤ 16; and is this cheaper in total chains than simply using more members? The one knob is m.

## 2. Readout R6(m)
At each observation each member's latch x̄_i (set at its last correction) seeds m probe chains that run freely with κ·Q_β (no latch, no pulse, no observation); at the next observation their current cells are counted; the prediction is the histogram of the N·m probe cells, smoothed with λ. The member's own current cell is not counted (it is one more such chain; R1 is R6 with m = 1 drawn from the members themselves). R6(m) is a Monte Carlo estimate of R3 with N·m samples. Probes are cheaper than members (no latch, no coupling, no pulse) but still cost chains; their cost is counted in §4.

Members are exactly as P1c C2, fast pulse, L frozen at 3τ_obs (P1c's best; no new tuning of the members).

## 3. Selection (development landscapes 7–12, already used in P1c selection; nothing new is learned about the evaluation set)
λ ∈ {10⁻¹, 3·10⁻², 10⁻², 10⁻³} for R6 at κ = 1, N = 64, m = 4; lowest median Δ/G; frozen before evaluation. A development look (600 observations, landscapes 7–12, N = 64) has already been taken and is disclosed in §8.

## 4. Evaluation (fresh landscapes 61–84, 24; 1000 observations, first 100 dropped; world seed 1000 + landscape)
- N ∈ {4, 8, 16, 32, 64} × m ∈ {1, 2, 4, 8, 16}, C2 members, R6 with frozen λ. Also R2 (P1c's readout) and R3 (bound) at the same runs.
- Matched-cost comparison: members only (C2, R2 frozen from P1c, and R1 with the frozen λ) at N′ = N(1 + m) for the same budgets where N′ ≤ 1024 is computed (N′ ∈ {8, 16, 32, 64, 128, 256, 512, 1024}).
- Primary outcome: m* = smallest m with median Δ/G ≤ ε at N = 64; and the smallest total chain budget N(1 + m) reaching ε, for probes vs members only.
- Secondary regime (3 per τ_w): N = 64, all m. κ ∈ {1/2, 1, 2} at N = 64, m = 4 (descriptive).

## 5. Stop rule (frozen now)
T1d: if no m ≤ 16 gives median Δ/G ≤ 0.1 at N = 64 in the primary regime, the line stops (label: "readout" if R3 ≤ ε at N = 64, else "members"). If it passes but probes are not cheaper than members-only at the same budget (members-only reaches ε at N′ ≤ the probe budget), this is reported as "probes give no saving" and the readout choice goes to P4 as a cost question.

## 6. Prior work and gap
- Predictive densities from particle filters: the mixture of propagators (Rao–Blackwellised predictive) and forecasting observables with particle filters (Hoogendijk et al., arXiv:1908.07204); log score from samples needs a density estimate (Krüger et al., scoringRules, arXiv:1709.04743).
- Ensemble forecasting with forecast sub-ensembles launched from each analysis member (weather prediction practice); kernel density smoothing of particles (Hürzeler & Künsch 1998).
- Neural sampling readouts are time averages over a window (Berkes et al. 2011; Buesing et al. 2011), the readout that failed in P1c.
Gap: whether a physical sampler ensemble can produce the predictive density by restarting cheap free-running chains from stored states, and at what chain budget, against the exact filter.

## 7. Hand-set values
ε = 0.1, N_max = 64, m_max = 16, L = 3τ_obs (from P1c), λ grid, landscapes 7–12 and 61–84, 1000 observations, burn-in 100, seeds; members-only budget cap 1024.

## 8. Disclosure (development look before this plan; landscapes 7–12, 600 observations, C2, L = 3τ_obs, κ = 1)
Median Δ/G at N = 64 (λ = 10⁻¹ / 3·10⁻² / 10⁻² / 10⁻³): R1 0.25 / 0.35 / 0.46 / 0.70; R2 0.12 / 0.13 / 0.13 / 0.14; R3 0.04; R6 m = 4: 0.07 / 0.08 / 0.09 / 0.12; m = 16: 0.05. At N = 16: R6 m = 16 0.10 / 0.11 / 0.13 / 0.16, R3 0.07. A short-time-propagator bump from each latch (analytic, R4) was worse (0.26) and is dropped. Code `code/phys/p1c.py` (extra readouts).
