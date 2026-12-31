# PLAN H1 v1 — accuracy gate for the hybrid filter on a changing Ising field (2026-12-31, draft)

Context: P4a showed the weightless physical update cannot be built or win on the 32-state world; P1c showed a
correction at device speed is far off (0.50). Decision (雅也, 12-31 02:45): hybrid H — p-bit chains run the world's
transition between observations as particle proposals; a digital unit weights by likelihood and resamples.
Consultations: plans/phys/consult_hybrid_next_1231.md and reviews/consult_redesign_result_1231.md.

## 1. One question, one knob
Question: on a partially observed, time-changing Ising field near the critical temperature, does a bootstrap
particle filter whose proposals are exact asynchronous Glauber dynamics (what p-bit chains do) reach the exact
filter's predictive accuracy within epsilon with N <= 256 particles? Knob: N only.
This is software and says nothing about cost; it is the precondition for the cost study (P4b). If it fails, H on
this world stops here (next candidate: block/local particle filter as a separate plan).

## 2. World W3
- L x L periodic square lattice, spins s_i in {-1,+1}, J = 1, h = 0, beta = beta_c = ln(1+sqrt 2)/2 (fixed by
  physics, not tuned).
- Continuous-time Glauber dynamics: each spin flips at rate k0 / (1 + exp(beta dE_i)), dE_i the energy change.
  Time unit tau_w = 1/k0 (one attempt per spin per unit time on average).
- Sensors: m sites, chosen as a fixed pattern spread over the lattice (equal spacing rule, not hand-picked).
  Observation times: Poisson, rate r_obs per tau_w. Each observation reads all m sensors; each read reports s_i
  flipped with probability eps (binary symmetric channel).
- Initial state: stationary distribution (exact at L = 3, 4; long burn-in otherwise).

## 3. Filters
- Exact (reference): forward recursion on all 2^(L^2) states with the continuous-time generator, propagated by
  uniformization between observations (L = 3: 512 states; L = 4: 65,536 states, sparse generator).
- H (bootstrap PF): N particles; between observations each particle runs Glauber dynamics exactly (Gillespie, i.e.
  a fresh asynchronous trajectory); at each observation weights = product over sensors of the channel likelihood;
  systematic resampling every observation; predictive distribution for the next observation = particle average
  propagated to the observation time (the particles themselves at that time).
- Prior baseline: stationary marginals (no observations used).

## 4. Outcomes
Primary: Delta/G = (L_H - L_exact) / (L_prior - L_exact), L = mean predictive log-loss of the next observation at
the sensors, pooled over observations; per world seed, then median over seeds. Pass: median Delta/G <= eps = 0.1
(same epsilon as P1) at some N <= 256 at L = 4.
Secondary (reported): posterior-marginal RMSE over all sites vs exact; same at sites at distance >= 2 from any
sensor; ESS before resampling (median and 5th percentile); Delta/G at L = 3.

## 5. Settings fixed before evaluation (no tuning on evaluation seeds)
- N grid {16, 32, 64, 128, 256, 512, 1024}.
- m, eps, r_obs: chosen on development seeds 1-6 by a rule written now: the problem must be informative
  (exact filter's gain G at least 20% of the prior loss) and not trivial (the N = 16 filter's Delta/G above eps).
  Search order: m in {2, 4} (L = 4), eps in {0.05, 0.1, 0.2}, r_obs in {0.5, 1, 2}; take the first combination in
  this order that meets both conditions; if none does, stop and report (S0).
- Length: 2,000 tau_w per run after burn-in (fixed).
- Evaluation: world seeds 101-124 (24), filter seeds paired; one run.

## 6. Stop rules
- S0: no informative and non-trivial setting on development seeds -> stop, report.
- S1: no N <= 256 passes at L = 4 -> H stops on W3; report the N needed and the ESS; next is a block PF plan.
- S2: the exact reference cannot be run at L = 4 within the compute budget -> report L = 3 only, no pass claim.

## 7. What this does not test
Cost (P4b), device mismatch and correlated device noise, finite device rates (the proposal is exact here),
resampling hardware, larger L (only after a pass; then the reference is a large-N filter checked at L = 4).

## 8. Prior work and difference
See /mnt/project-files/sims/phys/先行研究_ハイブリッドとイジング場_1231.md. Bootstrap PFs, analog PF hardware and
local PFs exist; kinetic-Ising hidden-state inference exists with mean-field methods. Not found: a p-bit-style
asynchronous Glauber proposal engine for filtering a partially observed changing Ising field, costed against the
same filter run digitally.
