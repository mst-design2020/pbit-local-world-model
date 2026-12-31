<!-- working file: everything below this line is entered -->

Title: Accuracy gate for a bootstrap particle filter with asynchronous Glauber proposals on a partially observed, time-changing Ising field, against exact, mean-field and block (Boyen-Koller) filters

Description: First registration in a line on probabilistic-bit (p-bit) hardware for sequential inference. An earlier
cost estimate (not registered; commit-frozen in the repository) found that a weightless physical correction of
free-running p-bit chains could not be set with the assumed bias circuit and did not compete on a small world. The design carried forward is hybrid: p-bit
chains run the world's transition between observations as particle proposals; a digital unit weights and resamples.
This study is software only and asks whether the problem needs a sampling filter at all: on an L = 4 periodic Ising
field with continuous-time Glauber dynamics at beta = ln(1 + sqrt 2)/2 (nominal), observed at m_obs sensors through
a binary symmetric channel at Poisson times, does a bootstrap particle filter with exact asynchronous Glauber
proposals reach the exact filter's accuracy within 0.1 of the exact-to-prior gap with N <= 256, while a factorized
(mean-field) filter and a 2x2 block (Boyen-Koller) filter do not? Plan, code and development results:
github.com/mst-design2020/pbit-local-world-model, branch claude/project-thread-w2pgdo, commit 688eace8592abdd11c2af90b3155f30bc01c8a57
(plans/phys/PLAN_H1_v2_4.md).

Hypotheses / questions (no direction claimed): Q1 (primary decision): on the primary combination, the PF passes at
some N <= 256 and both cheap filters fail. Readings fixed in advance: (a) PF passes and both cheap filters fail ->
a cost study follows; (b) a cheap filter passes -> too easy at this size (stop); (c) no N <= 256 passes -> stop.
(b) is checked first, then (a), otherwise (c). A cheap filter passes by the same rule as the PF (both medians <= 0.1).
The primary combination was chosen on development seeds among those where both cheap filters failed on the sensor
score, so (b) tests whether that failure holds on new seeds.

Design: simulation. World seeds 101-124 (24), 4 filter replicates per seed, N in {16, 32, 64, 128, 256, 512, 1024}.
Run length 2,000 time units (1/k0). Primary combination selected on development seeds 1-6 by the written rule
(informative: exact gain >= 20% of the prior sensor loss and >= 10% of ln 2 for hidden sites; both cheap filters'
sensor Delta/G > 0.1; largest sensor gain in nats; if none, stop): m_obs = 4, q = 0.05, r_obs = 0.5 (development medians: exact sensor gain 0.665 nats = 0.32 of the prior loss; mean-field Delta/G sensors 0.32, hidden 0.29; block Delta/G sensors 0.14, hidden 0.10). Development grid: 12 of 18 combinations informative; in 8 of 18 both cheap filters have sensor Delta/G > 0.1 (all at r_obs = 0.5 or with q = 0.2); 4 eligible; full table in results/phys/h1_dev_select.json.
Disclosure: the plan said "largest G_sensor" without units. After 2 of the 18 development combinations had been seen
(both with m_obs = 2), this was fixed as the gap in nats; the code had first used the gap as a fraction of the prior
loss. Under the fraction reading the primary would be m_obs = 2, q = 0.05, r_obs = 0.5 (0.387 vs 0.316). All 18
combinations are evaluated, and that combination's result is reported as a sensitivity next to the primary.
Other clarifications before evaluation (plan note): the sensor-neighbourhood near-exact filter is dropped (cost);
the block filter's observation update is one joint Bayes update per block; at L = 3 some outside neighbours share a
block (an extra approximation there); mean-field and block filters run in a numba copy equal to the reference code
to 1e-15.

Outcomes: sensor score = mean predictive log-loss of the joint sensor reading at each observation; hidden-site score
= mean posterior-marginal log-loss of the true spin at non-sensor sites. Delta/G = (L_filter - L_exact) / (L_prior -
L_exact) per world seed (PF losses averaged over replicates first), median over seeds. A filter passes if both medians
<= 0.1 (point estimate); bootstrap 95% CI over seeds (10,000 resamples, seed 20261231) and the fraction of seeds
<= 0.1 reported. PF hidden marginals from weighted particles before resampling, clipped as (N W + 0.5)/(N + 1).

Reported, not used for the decision: smallest passing N for all 18 combinations (L = 4) and at L = 3; beta = 0.3 on the
primary combination; ESS; clipping frequency (hidden sites where every particle agrees) and its cost in nats; hidden-site marginal RMSE against exact; the hidden-site score at sites at distance >= 2 from every sensor; the count of combinations where a cheap filter passes.

Analysis run once: python3 code/phys/h1_eval.py (reads the frozen results/phys/h1_dev_select.json) then python3 code/phys/h1_analyze.py. PF replicate seeds 100 x world seed + replicate, the same for every N; initial particles nested across N.

Not tested: hardware cost, device mismatch, correlated device noise, finite device rates, larger L.
