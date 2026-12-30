# PLAN H1 v2.4 — does a changing Ising field need a particle filter, and how many particles? (2026-12-31, draft)

Changes from v1 (reviews: separate Claude, ChatGPT, Gemini, all "revise then proceed"): v1's pass was close to
certain (exact proposals, few sensors) and would only show the PF beats doing nothing. v2 adds cheap digital filters
and a "too easy" stop, scores hidden sites as well as sensors, defines the predictive and the exact recursion,
renames the channel noise, fixes sensor coordinates, removes the burn-in inconsistency and the compute stop
(exact L = 4 costs about 1 min per run), adds filter-seed replicates and the statistics.

v2.1 (separate Claude, round 2): the sensor-neighbourhood filter was nearly exact (12 of 16 sites at m = 4), so it
becomes a reported near-exact reference and the cheap comparator is the radius-0 version; both cheap filters'
dynamics are now specified; reading (a) is worded per combination and S0b applies to every combination; PF
hidden-site marginals get a fixed clipping rule; the hidden-site gap gets a floor; a cost note.

v2.2 (Gemini, round 2; ChatGPT accepted v2): sensor count named m_obs; hidden-site formula; a cheap filter
'passes' by the same two-score rule as the PF; weights before resampling; replicate averaging stated.

v2.3 (separate Claude, round 3): the radius-0 sensor-joint filter was the same as mean field (no two sensors are
neighbours), so cheap 2 is now a block (Boyen-Koller) filter with four 2x2 blocks; S0b wording matched; clipping cost
reported.

v2.4 (ChatGPT, round 3; separate Claude non-blocking): block observation update defined for several sensors in one
block; L = 3 block approximation noted. Status: design frozen after v2.4 (separate Claude round 4, Gemini v2.3,
ChatGPT v2.3 + this clarification).

Context: hybrid H chosen by 雅也 (12-31 02:45): p-bit chains run the transition between observations as particle
proposals; a digital unit weights and resamples. H1 is software and says nothing about cost (that is P4b).

## 1. Question and knob
On a partially observed changing Ising field (L = 4), does a bootstrap particle filter with exact asynchronous
Glauber proposals reach the exact filter's accuracy within e_gate = 0.1 with N <= 256, while the cheap digital
filters do not? Knob: N. The cheap filters have no knob.
Readings: (a) on the primary combination the PF passes and both cheap filters fail -> at least one setting of this world
needs more than the cheap filters; go to P4b (cost). (b) a cheap filter passes on the primary combination -> too easy
at this size (S0b); stop and report. S0b is also evaluated on every combination and the count reported.
H1 shows only what accuracy needs; whether any filter is cheap in hardware is decided in P4b (at L = 4 every filter
here is cheap digitally).
(c) no N <= 256 passes -> H on W3 stops (S1); report the N needed and the ESS.

## 2. World W3
- L x L periodic lattice, s_i in {-1,+1}, J = 1, h = 0, beta = beta_c = ln(1+sqrt 2)/2, nominal only (at L = 4 the
  correlation length is capped by L; no claim about criticality). Secondary run at beta = 0.3.
- Continuous-time Glauber: spin i flips at rate k0 / (1 + exp(beta dE_i)); tau_w = 1/k0.
- Sensors, m_obs of them (fixed rule: sites (i, j) with i, j in {0, floor(L/2)}): L = 4: m_obs = 2 at (0,0),(2,2); m_obs = 4 at
  (0,0),(0,2),(2,0),(2,2) (the m_obs = 2 set is a subset of the m_obs = 4 set). L = 3 (secondary): m_obs = 2 at (0,0),(1,1); m_obs = 4 at (0,0),(0,1),(1,0),(1,1).
- Observations at Poisson times, rate r_obs per tau_w; each reads all m_obs sensors through a binary symmetric channel
  with flip probability q (q > 0, so every likelihood is positive).
- Initial state: exact stationary sample; every filter starts from the stationary distribution; every observation
  is scored, the first one against the stationary predictive.

## 3. Filters
- Exact: joint distribution over all 2^(L^2) states. Between observations it is propagated through exp(tQ) by
  uniformization (sparse, Lambda = max exit rate). At an observation: predictive p(y_k | y_1:k-1) =
  sum_x p_pred(x) l(y_k | x); posterior = p_pred(x) l(y_k | x) / p(y_k | y_1:k-1).
- PF (H): N particles, each propagated by its own exact Gillespie trajectory between observations. Predictive
  p_hat(y_k | y_1:k-1) = (1/N) sum_n l(y_k | x_n) with the particles at time t_k (the PF's likelihood increment,
  positive because q > 0); weights l(y_k | x_n); weights computed at t_k before systematic resampling, which is done at every observation.
- Factorized (mean-field) filter (cheap 1): product of site marginals p_i = P(s_i = +1). Between observations
  dp_i/dt = E[rate(-1 -> +1)] (1 - p_i) - E[rate(+1 -> -1)] p_i, each expectation taken exactly over the product of
  the 4 neighbours' marginals (2^4 terms); fixed step 0.01 tau_w (RK4). At an observation the sensor marginals get
  the exact Bayes update under the product assumption. Known weakness: mean field orders at beta = 0.25, so at
  beta_c the symmetric state is unstable; it is a weak baseline and is stated as such.
- Block filter (cheap 2, Boyen-Koller): the lattice is split into 2x2 blocks (four blocks at L = 4; at L = 3 the
  blocks are 2x2, 2x1, 1x2, 1x1 from the origin); exact joint within each block (16 states), product across blocks.
  Within a block, flip rates use the exact average over the product of the outside neighbours' site marginals
  (taken from the other blocks); blocks are propagated together with a fixed step of 0.01 tau_w (RK4) and projected
  back to the block product after each step. Observation update: each block's joint is multiplied by the product of the likelihoods of all
  sensor readings in that block and renormalised (one joint Bayes update). At L = 3 some outside neighbours share a
  block (e.g. site (2,0)), so averaging over their separate marginals is an extra approximation there. It carries
  short-range correlations at a cost far below the exact filter.
- Sensor-neighbourhood filter (reported only, near-exact reference): exact on the sensors and nearest neighbours
  (12 of 16 sites at L = 4, m_obs = 4; 10 at m_obs = 2), the rest factorized as in cheap 1. Not used for S0b; P4b may reuse it as the
  light-cone comparator.
- Prior: stationary distribution.

## 4. Outcomes
- Primary (sensors): L_f = mean of -log p_f(y_k | y_1:k-1) over observations (joint over the m_obs readings).
  Delta/G = (L_f - L_exact) / (L_prior - L_exact), with L and G pooled per world seed (L_f averaged over
  filter-seed replicates first, then the ratio), then the median over world seeds.
- Co-primary (hidden sites): mean posterior-marginal log-loss of the true spin at all non-sensor sites at each
  observation time (after the update), same Delta/G form, with loss -log p_f(s_i^true | y_1:k) per site. PF marginals from the weighted particles before
  resampling, clipped as p = (N W + 0.5) / (N + 1), W the weight of particles with s_i = +1 (fixed now); how often
  clipping changes a value, and its cost in nats (about 0.5/N per confidently predicted site), are reported per N.
- Pass for a filter (PF or cheap; S0b uses the same rule): both medians <= e_gate = 0.1 (point estimate); bootstrap 95% CI over world seeds and the
  fraction of seeds <= 0.1 reported.
- Reported: smallest passing N for every (m_obs, q, r_obs) combination on the evaluation seeds; the same at L = 3
  (change from L = 3 to 4 is what P4b needs); ESS before resampling (median, 5th percentile); RMSE of marginals;
  hidden-site score at distance >= 2 from sensors (L = 4 only).

## 5. Settings fixed before evaluation
- N grid {16, 32, 64, 128, 256, 512, 1024}; the 256 cap is provisional until P4b's cost terms exist.
- Development seeds 1-6, full grid m_obs in {2, 4}, q in {0.05, 0.1, 0.2}, r_obs in {0.5, 1, 2}; all 18 reported.
  Primary combination = among those with G_sensor >= 20% of L_prior, G_hidden >= 10% of ln 2, and both cheap
  filters' sensor Delta/G > 0.1, the one with the largest G_sensor. (This selection favours reading (a); hence S0b is
  also reported on every combination.) If none, S0 (too easy for this size, or uninformative) -> stop and report.
- Length 2,000 tau_w per run. Evaluation world seeds 101-124 (24); 4 filter-seed replicates per world seed,
  common random numbers across N. One evaluation run.

## 6. Stop rules
S0 no informative, non-trivial combination on development seeds. S0b a cheap filter passes on the primary
combination on evaluation (also reported, not used for the decision, on every combination).
S1 no N <= 256 passes. Each stops H on W3 at this size; the report says which.

## 7. Not tested here
Cost (P4b, including light-cone fairness and the digital Glauber PF comparator), device mismatch, correlated device
noise, finite device rates, resampling hardware, larger L.

## 8. Prior work
/mnt/project-files/sims/phys/先行研究_ハイブリッドとイジング場_1231.md; factorized filtering (Boyen & Koller 1998),
local particle filters (Rebeschini & van Handel 1301.6585).

## Clarifications before the evaluation (v2.4 note, 2026-12-31 04:00 JST; development grid partly run)
- "Largest G_sensor" in section 5 means the gap in nats (L_prior - L_exact), median over development seeds.
  (Written after seeing 2 of 18 development combinations; the code first used the gap as a fraction.)
- Common random numbers across N: the same filter seed for every N and nested initial particles; later random
  streams differ with N (a resampling filter cannot share them exactly).
- The sensor-neighbourhood near-exact filter (reported only) is dropped: with a 4,096-state block and a 0.01 step it
  costs far more than the exact filter. Not used for any decision.
- Sensitivity: the primary under the fraction reading (m_obs = 2, q = 0.05, r_obs = 0.5) is reported next to the primary.
- The mean-field and block filters are run with a numba copy of the same code (equal to rounding, 1e-15).
- PF clipping frequency = hidden sites where every particle agrees; clipping cost = nats added at such sites when
  they are right.
