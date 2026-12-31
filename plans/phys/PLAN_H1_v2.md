# PLAN H1 v2 — does a changing Ising field need a particle filter, and how many particles? (2026-12-31, draft)

Changes from v1 (reviews: separate Claude, ChatGPT, Gemini, all "revise then proceed"): v1's pass was close to
certain (exact proposals, few sensors) and would only show the PF beats doing nothing. v2 adds cheap digital filters
and a "too easy" stop, scores hidden sites as well as sensors, defines the predictive and the exact recursion,
renames the channel noise, fixes sensor coordinates, removes the burn-in inconsistency and the compute stop
(exact L = 4 costs about 1 min per run), adds filter-seed replicates and the statistics.

Context: hybrid H chosen by 雅也 (12-31 02:45): p-bit chains run the transition between observations as particle
proposals; a digital unit weights and resamples. H1 is software and says nothing about cost (that is P4b).

## 1. Question and knob
On a partially observed changing Ising field (L = 4), does a bootstrap particle filter with exact asynchronous
Glauber proposals reach the exact filter's accuracy within e_gate = 0.1 with N <= 256, while the cheap digital
filters do not? Knob: N. The cheap filters have no knob.
Readings: (a) PF passes and both cheap filters fail -> the world needs a sampling filter; go to P4b (cost).
(b) a cheap filter passes -> the world is too easy at this size (S0b); a PF is not needed; stop and report.
(c) no N <= 256 passes -> H on W3 stops (S1); report the N needed and the ESS.

## 2. World W3
- L x L periodic lattice, s_i in {-1,+1}, J = 1, h = 0, beta = beta_c = ln(1+sqrt 2)/2, nominal only (at L = 4 the
  correlation length is capped by L; no claim about criticality). Secondary run at beta = 0.3.
- Continuous-time Glauber: spin i flips at rate k0 / (1 + exp(beta dE_i)); tau_w = 1/k0.
- Sensors (fixed rule: sites (i, j) with i, j in {0, floor(L/2)}): L = 4: m = 2 at (0,0),(2,2); m = 4 at
  (0,0),(0,2),(2,0),(2,2). L = 3 (secondary): m = 2 at (0,0),(1,1); m = 4 at (0,0),(0,1),(1,0),(1,1).
- Observations at Poisson times, rate r_obs per tau_w; each reads all m sensors through a binary symmetric channel
  with flip probability q (q > 0, so every likelihood is positive).
- Initial state: exact stationary sample; every filter starts from the stationary distribution; every observation
  is scored, the first one against the stationary predictive.

## 3. Filters
- Exact: joint distribution over all 2^(L^2) states. Between observations it is propagated through exp(tQ) by
  uniformization (sparse, Lambda = max exit rate). At an observation: predictive p(y_k | y_1:k-1) =
  sum_x p_pred(x) l(y_k | x); posterior = p_pred(x) l(y_k | x) / p(y_k | y_1:k-1).
- PF (H): N particles, each propagated by its own exact Gillespie trajectory between observations. Predictive
  p_hat(y_k | y_1:k-1) = (1/N) sum_n l(y_k | x_n) with the particles at time t_k (the PF's likelihood increment,
  positive because q > 0); weights l(y_k | x_n); systematic resampling at every observation.
- Factorized (mean-field) filter: product of site marginals; between observations each marginal follows the
  Glauber rate averaged over its neighbours' marginals (mean-field ODE, solved with a fixed step of 0.01 tau_w);
  at an observation the sensor marginals get the exact Bayes update under the product assumption.
- Sensor-neighbourhood filter: exact filter on the sensors and their nearest neighbours; spins outside are
  treated as independent with their current factorized marginals. (P4b reuses it as the light-cone comparator.)
- Prior: stationary distribution.

## 4. Outcomes
- Primary (sensors): L_f = mean of -log p_f(y_k | y_1:k-1) over observations (joint over the m readings).
  Delta/G = (L_f - L_exact) / (L_prior - L_exact), with L and G pooled per world seed (filter-seed replicates
  averaged first), then the median over world seeds.
- Co-primary (hidden sites): mean posterior-marginal log-loss of the true spin at all non-sensor sites at each
  observation time (after the update), same Delta/G form.
- Pass for a filter: both medians <= e_gate = 0.1 (point estimate); bootstrap 95% CI over world seeds and the
  fraction of seeds <= 0.1 reported.
- Reported: smallest passing N for every (m, q, r_obs) combination on the evaluation seeds; the same at L = 3
  (change from L = 3 to 4 is what P4b needs); ESS before resampling (median, 5th percentile); RMSE of marginals;
  hidden-site score at distance >= 2 from sensors (L = 4 only).

## 5. Settings fixed before evaluation
- N grid {16, 32, 64, 128, 256, 512, 1024}; the 256 cap is provisional until P4b's cost terms exist.
- Development seeds 1-6, full grid m in {2, 4}, q in {0.05, 0.1, 0.2}, r_obs in {0.5, 1, 2}; all 18 reported.
  Primary combination = among those with G_sensor >= 20% of L_prior and both cheap filters' sensor Delta/G > 0.1,
  the one with the largest G_sensor. If none, S0 (too easy for this size, or uninformative) -> stop and report.
- Length 2,000 tau_w per run. Evaluation world seeds 101-124 (24); 4 filter-seed replicates per world seed,
  common random numbers across N. One evaluation run.

## 6. Stop rules
S0 no informative, non-trivial combination on development seeds. S0b a cheap filter passes on evaluation.
S1 no N <= 256 passes. Each stops H on W3 at this size; the report says which.

## 7. Not tested here
Cost (P4b, including light-cone fairness and the digital Glauber PF comparator), device mismatch, correlated device
noise, finite device rates, resampling hardware, larger L.

## 8. Prior work
/mnt/project-files/sims/phys/先行研究_ハイブリッドとイジング場_1231.md; factorized filtering (Boyen & Koller 1998),
local particle filters (Rebeschini & van Handel 1301.6585).
