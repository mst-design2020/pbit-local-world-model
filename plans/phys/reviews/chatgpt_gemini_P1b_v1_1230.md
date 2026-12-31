# ChatGPT on P1b v1 — proceed after fixes
A1 applies the optimal proposal without reweighting by Z(x)=sum K(x,x')p(y|x'): biased even as N->inf, not just finite-N error. T1 could reject for algorithmic bias rather than ensemble size; fix or implement a population-level alternative first. kappa band meaningful as engineering result; separate sampling error from systematic error. Prior work: feedback PF, interacting particle systems / Fleming–Viot, EnKF, resampling-free particle methods.
# Gemini on P1b v1 — proceed after fixes
Stage A assumes exact local proposal sampling a pulse won't execute. T1 sensible as engineering gate; may conflate sample budget with architecture (sigma_obs, multimodal trapping). kappa band informative only relative to compute-matched resampled PF (A2). Prior work: SMC^2, EnKF (Evensen), auxiliary/local-proposal SMC, unweighted neural sampling, filtering stability under misspecified drift. Leakage: EXPF closure tuned on same 12 dev landscapes — keep separate from T1. Freeze evaluation seeds before interpreting T2.

# Round 2 on P1b v2
- Separate Claude: proceed after fixes — define how pulse and free run share world time, delta < tau_obs; R2 counts pulse?; add third failure label "readout".
- ChatGPT: proceed after fixes — finite pulse relaxation is not exact conditional sampling; report its approximation error vs exact conditional kernel before interpreting T1; freeze delta on 1–6.
- Gemini: proceed after fixes — document how kappa scales the pulse (large kappa over-concentrates); cross-check T2 kappa band with a fixed untuned readout (R1, lambda 1e-3).

# Round 3 on v2.1 §9
- ChatGPT: proceed after fixes — label A1′−A1 as filtering-performance discrepancy; also report direct kernel distance. (Done §9.7.)
- Gemini: proceed after fixes — report pulse saturation κδ/τ_mix next to the κ band. (Done §9.7.)
- Separate Claude: proceed after fixes — R3 anchor through pulse; N→∞ R2 is numerical. (Done §9.7.)

# Result review (stage A)
- Separate Claude: accept after fixes — no bug found (Expm vs scipy 3e-11, N→∞ agrees with N=128 Gillespie, pulse energy and timing right). But "limited by δ < τ_obs" is wrong: longer pulses hurt because the pulse targets π·lik and erases the prediction; tempering α<1 also worse (post hoc, landscapes 13–14). Next step if any: member that keeps its pre-pulse state. (Fixed in the result text.)
- ChatGPT: accept after fixes — discrepancy mixed readouts (0.27; matched 0.23); call it finite-pulse architectural bias, not an intrinsic p-bit limit; end the line; memory-retaining pulse only as a separate hypothesis. (Fixed.)
- Gemini: accept as is — caveat δ at grid edge; kernel TV small but compounds; next, if any, local reweighting or light resampling on the same benchmark.

# P1c plan v1.1, round 1
- Separate Claude (on v1): proceed after fixes — C1 cannot be built, make C2 the test; sweep pulse rate; κ on pulse; latch cost; prior work (sequential MCMC, FPF, nudging). No code bugs (C1 at L=30τ_obs equals A1 to 1e-12). → v1.1.
- ChatGPT: do not proceed — latch kept without Z(x̄) reweighting, so C1 at L→∞ is A1, not Bayes. → v1.2 §10.1 (by design; bias measured, labelled).
- Gemini: proceed after fixes — report cut-pulse fraction in the s sweep; note τ-dependent coupling as unmodelled control cost; prior work (IF2, SMC samplers, AIS, Landauer). → v1.2 §10.2–10.3.
# P1c v1.2, round 2
- ChatGPT: proceed after fixes — measure missing-weight bias on 37–60 (not carry P1b's 0.022); distinguish asymptotic bias from finite-pulse error. → §10.5.
- Gemini: proceed after fixes — report C1 at L→∞ separately from finite-L error. → §10.5 (A1 N→∞ = C1 at L→∞).
# P1c result
- Separate Claude: accept after fixes — label depends on which readout the N→∞ test uses; "local coupling" names the wrong cause; no bug in R2; next: readout from the latches.
- ChatGPT: accept after fixes — mixed-readout label bug, correct label "readout"; narrow to population-level success with finite-N readout failure (R3 is a model bound).
- Gemini: accept (verdict cut off in copy; same label bug) — members work at population level; pulse speed-up and latch-coupling reset are unsolved hardware costs; next: chip-readable readout on unused landscapes.
# P1d v1, round 1
- Separate Claude: proceed after fixes — matched-chain comparison unfair and predetermined (independent members carry more information); per-probe cost c and break-even; own λ for members-only; cost comparison primary; T1d near-certain pass, add N=16; fan-out cost; prior work (island particle models, branching, Silverman). R6 code checked, no bug.
- ChatGPT: proceed after fixes — chain count ≠ physical cost; verify variable-interval propagation; landscape-level bootstrap and pass fraction; prior work (branching PF, ensemble perturbation, multiple-proposal MC).
- Gemini: proceed after fixes — report flip budget, same λ grid for members-only; fan-out overhead; prior work (QMC/stratified ensembles, PO/ETKF sub-ensembles).
# P1d v1.1, round 2
- ChatGPT: proceed as is (c* is sensitivity not cost; fan-out means no hardware advantage claim; report stability of minimum-cost configurations).
- Gemini: proceed after fixes — tune R6 λ on same (N,m) grid as R1; report probe error by gap length. → v1.2 §10.
# P1d result
- Separate Claude: accept after fixes — c* uncertainty (bootstrap 0.38–0.94, 12% undefined), probes are ideal draws; next P4 cost of c, pause probe line.
- ChatGPT: accept after fixes — simulate probe chains instead of oracle draws (checked: same law, agreement within noise).
- Gemini: accept as is — c* arithmetic not hardware verdict; next P4 cost-feasibility; not P2 yet.
