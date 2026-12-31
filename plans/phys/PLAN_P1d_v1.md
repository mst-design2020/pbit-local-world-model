# P1d plan v1.2: a readout a chip can produce, from the latches (2026-12-31)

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

## 9. v1.1 changes after round 1 (all three "proceed after these fixes"; overrides §3–5 where they differ)
**9.1 Cost comparison is primary; chain count is not cost (all three).** Members carry a latch, a τ-dependent coupling and a correction pulse; probes do not. Comparing N(1+m) chains against N′ members is renamed "matched chain count" and is not called matched cost. Primary outcome: with a per-probe cost c relative to one member (c ∈ (0, 1]), the cheapest budget reaching median Δ/G ≤ ε is B_probe(c) = min over (N, m) of N(1 + c·m) and B_mem = min N′ for members only; the break-even c* where B_probe(c*) = B_mem is reported. A probe flips at the free-run rate for one interval, a member also during its pulse of 3τ_obs member time, so by flip count alone c ≈ 0.25; this is reported as one reference point, not as the cost (Gemini's flip budget).
**9.2 Members-only gets its own readout tuning (separate Claude, Gemini).** Members-only R1 has its λ selected on landscapes 7–12 separately for each N′, from {3·10⁻¹, 10⁻¹, 3·10⁻², 10⁻², 10⁻³}; R6 uses the same grid (selected at N = 64, m = 4). R2 frozen from P1c is also reported.
**9.3 T1d is a gate; a harder check added (separate Claude).** The development look already gives 0.07 at m = 4, so T1d (N = 64) is a sanity gate. A harder descriptive check: smallest m reaching ε at N = 16.
**9.4 Uncertainty (ChatGPT).** For every headline number: landscape-level bootstrap 95 % interval of the median (10 000 resamples, seed 20261231) and the fraction of the 24 landscapes with Δ/G ≤ ε.
**9.5 Variable intervals (ChatGPT).** Probes run from each member's latch time to the next observation, i.e. the actual interval (checked in code: they are drawn from exp((t_obs − t_l)κQ_β)).
**9.6 Unmodelled costs (separate Claude, Gemini).** Writing a latch into m probe chains at each observation (fan-out and routing) is not modelled; stated as a limit next to the pulse speed-up and the coupling reset from P1c.
**9.7 Prior work added.** Island particle models (Vergé, Dubarry, Del Moral & Moulines 2015), branching / offspring particle methods (Crisan & Lyons), multiple-proposal Monte Carlo, ensemble forecast perturbation and sub-ensembles (perturbed observations, ETKF), bandwidth selection (Silverman 1986). The estimator (mixture of propagators by forward samples) is standard; what is new is only the physical resource trade-off.

## 10. v1.2 after round 2 (ChatGPT "proceed as is"; Gemini "proceed after these fixes"); frozen with this commit
**10.1 Same tuning freedom (Gemini).** R6's λ is selected on landscapes 7–12 for every (N, m) of the evaluation grid, from the same λ grid as members-only R1 (per N′). Script `code/phys/p1d_select.py`, frozen in `results/phys/p1d_frozen.json`.
**10.2 Error by gap length (Gemini).** For R6 at the frozen λ, Δ/G is also reported separately for observations whose preceding gap falls in the lower, middle and upper third of gaps (per landscape). The probes' propagation over the actual gap is what a free-running chain does (the fast pulse takes no world time, so nothing is cut), but long gaps may still behave differently.
**10.3 Stability of the cheapest configuration (ChatGPT).** The fraction of landscapes on which each (N, m) and each N′ is the cheapest one reaching ε (at c = 0.25 and c = 1) is reported, not only the median.
c* is a break-even sensitivity value, not a measured hardware cost; with fan-out and routing unmodelled, even a favourable c* does not establish a hardware advantage (ChatGPT).
