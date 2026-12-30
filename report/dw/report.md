# Finite-sample Monte Carlo error and an adaptive averaging window in greedy route choice: five pre-registered simulation studies on a changing grid

Masaya Kato (independent researcher, M.S.T. Design, Saiki, Oita, Japan; ORCID 0009-0001-6803-654X)

Technical report, December 2026

Code, plans and raw results: `code/dw/`, `plans/dw/`, `results/dw/` in https://github.com/mst-design2020/pbit-local-world-model (MIT License). Pre-registrations: osf.io/4keba, osf.io/g4q6c, osf.io/fw8h2, osf.io/fk82v, osf.io/9ehyd.

The experiments, analysis and drafting were carried out with the assistance of an AI system (Claude, Anthropic); the author chose the questions and directions and is responsible for the content.

## Abstract

We study daily route choice on an 8×8 grid road network whose congestion pattern changes over time. Edge states follow a ferromagnetic Ising prior and change by Glauber dynamics at rate ρ per edge per day; only the travel times on the chosen route are observed. The agent's belief is tracked by a warm-started Gibbs sampler, and the route is chosen greedily on the estimated congestion probabilities. Five studies were pre-registered on OSF and run in sequence, each after the previous result was known. (1) Running more Gibbs sweeps per day (1024 instead of 16) improved next-day predictive log loss by about 11% (ratio 0.894, 95% CI 0.889 to 0.899), but did not improve regret: greedy regret was 11% higher. (2) Using the mean of one random block of 16 sweeps from the 1024-sweep chain for the decision, instead of the full mean, reduced greedy regret by about 38% in a slowly changing environment (ratio 0.620, CI 0.544 to 0.706) and increased it in a fast-changing one (1.179). Mixing in random routes at a similar rate did not help, while a control built from independently drawn per-edge errors, scaled so that the chosen route differed from the full-mean route about as often, did about as well as the single block. The results suggest that perturbing the estimated costs can improve greedy decisions when change is slow; they do not show that correlated errors are needed. (3) A rule that sets the averaging window b (the number of consecutive sweeps averaged for the decision) each day from the agent's own route-switching history had 4% lower regret than the best single fixed b (0.959, CI 0.938 to 0.982), but the belief used the true ρ, and a table of the best b per ρ did better (0.903). This primary hypothesis was chosen after looking at results on separate power-analysis seeds, so the nominal error rate does not cover that choice. (4) With a fixed wrong ρ in the belief, the same rule had 5% higher regret than the fixed b (1.046, CI 1.033 to 1.059). (5) When the agent estimated ρ online from its own observations and used the estimate both for the belief's forgetting and for looking up b in the table, regret was about 4% lower than with the same estimated belief and a fixed b (0.962, CI 0.948 to 0.977). The improvement was concentrated in faster-changing environments, with a loss in the slowest one, and the results do not show that it came from choosing the window that suits the true ρ. The gains from choosing the averaging window (EX2, T2a) are small. The main evaluations use one problem class and one grid size; only the Q1 prediction result was checked on a second grid size. No hardware was built or measured.

## 1. Motivation and scope

Probabilistic bits (p-bits) are stochastic binary units proposed as building blocks for probabilistic computing and Ising machines [Camsari et al. 2017; Aadit et al. 2022]. The studies here are CPU simulations and say nothing about the speed or energy of such hardware. We ask how sampling-based inference affects decisions when the environment being modelled keeps changing. In earlier, unregistered work in this repository we found that a warm-started Gibbs sampler can track a changing Ising posterior and that, on 8×8 and 16×16 grids, greedy route choice on its estimates beat a factored filter in some conditions. The studies reported here ask a narrower question: how does the amount of sampling per decision change prediction and decision quality, and can the agent set that amount from what it observes?

The five studies were planned in sequence, and each registration states the results of the studies before it. We report all of them, including results that did not support the hypotheses. They are not independent replications of one hypothesis. We make no claim about hardware speed or energy. All results are CPU simulations of a small problem.

The problem is a non-stationary version of the combinatorial semi-bandit, in which the agent chooses a path and observes the edges on it [Chen, Wang & Yuan 2013; Kveton et al. 2015]. Thompson sampling and its use with approximate posteriors are reviewed in Russo et al. [2018]; approximate posteriors can harm Thompson sampling [Phan et al. 2019]. Non-stationary bandits are usually handled by discounting or sliding windows [Garivier & Moulines 2011; Raj & Kalyani 2017] or by predictive sampling [Liu, Van Roy & Xu 2023]. Greedy policies can work well when the data themselves provide variation [Bastani, Bayati & Khosravi 2021]. Perturbing the estimate before a greedy decision resembles follow-the-perturbed-leader [Kalai & Vempala 2005]; here, however, the perturbation is not added on purpose but is the Monte Carlo error of the inference itself. Choosing how much to compute before acting is studied as metareasoning or resource-rational analysis [Russell & Wefald 1991; Lieder & Griffiths 2020], and taking only a few samples before a decision can be reasonable when time is costly [Vul et al. 2014]. Estimating how fast the environment changes and adjusting the learning rate to it is studied in human and animal learning [Behrens et al. 2007; Piray & Daw 2021]. A factored filter for multivariate Markov chains, which we use as a comparison in Q1, is given by Choi, Wang & Wolfer [2026].

## 2. Problem

**Network.** An 8×8 grid of nodes with 112 edges; the origin and destination are opposite corners. Each edge e has a free-flow time drawn uniformly from [1, 2] per instance and a binary state x_e (1 = congested).

**Prior and dynamics.** The prior is p(x) ∝ exp(h Σ_e x_e + J Σ_(e,f) x_e x_f), where (e, f) runs over pairs of edges that share a node, J = 1.2, and h is calibrated so that the mean prior marginal is 0.3. The states change by continuous-time Glauber dynamics, simulated exactly: each day has a Poisson(ρE) number of refresh events at uniformly chosen edges, and a refresh redraws the edge from its conditional distribution given its neighbours. This leaves the prior invariant. EX2, T1 and T2a use ρ ∈ {0.001, 0.002, 0.003, 0.01, 0.03, 0.05, 0.1, 0.3}; Q1 and EX1 used other sets (below).

**Observation.** Each day the agent picks a route and observes, for each edge on it, y_e = t0_e (1 + a x_e) + ε with a = 0.5 and ε ~ N(0, 1). The horizon is T = 1000 days.

**Regret.** Daily regret is the expected (noise-free) travel time of the chosen route minus that of the best route for the true state. We report the mean over 1000 days.

**Belief.** The posterior over x is an Ising model with the observations entering as external fields. Between days, the belief's field is moved toward the prior by an independent-refresh approximation: an edge keeps its state with probability γ = exp(−ρ) and is otherwise redrawn from its prior marginal. The coupling J is kept. The belief is tracked by a Gibbs sampler that is warm-started from the previous day's state and runs k sweeps per day (one sweep updates every edge once); no sweeps are discarded as burn-in. The belief is therefore an approximation: it does not use the true, neighbour-dependent transition model. In Q1 a factored filter [Choi, Wang & Wolfer 2026] was also run for comparison.

**Decision.** The default decision is greedy: the shortest path on expected travel times computed from estimated congestion probabilities. The estimate is the Rao-Blackwellized mean of the conditional probabilities over the sweeps used. From EX1 on, the sampler always runs 1024 sweeps per day, the 1024 sweeps are divided into 1024/b non-overlapping blocks of b consecutive sweeps, and the decision uses the mean over one block chosen at random (b = 1024 means the full mean). We call b the averaging window. A smaller window leaves more Monte Carlo error in the estimate used for the decision. In Q1, Thompson sampling used the chain's final state of the day as its posterior sample. The belief itself is the same for every b.

## 3. Common methods

**Pre-registration.** Each study was registered on OSF before its evaluation data existed. The registration fixed the hypotheses, decision rules, sample size, code commit and the analysis command. The analysis was run once. Deviations are reported in each section. Tuning used separate seeds that were not used for any test.

**Statistics.** Ratios are of means over instances (seeds), so instances with zero regret do not cause problems. When a ratio is summarized over several ρ, we use the geometric mean over ρ, with equal weight on each ρ value; the average therefore depends on the chosen set of ρ values. Intervals are paired percentile bootstrap intervals over instances, with one instance holding all arms and all ρ, 20000 resamples and a fixed seed.

**Review.** AI systems (ChatGPT, Gemini, a separate Claude instance and, from T2a on, Grok) were used to review the plans and results. These reviews were not independent peer review. Records are in `plans/dw/`.

**Runs.** Large evaluations were split over up to four machines with the same code commit; every attempt was logged. In EX1 to T2a no evaluation seed was dropped or replaced.

## 4. Study Q1: more sweeps per day (osf.io/4keba)

**Question.** Does running more sweeps per day improve (A) next-day prediction and (B) closed-loop regret?

**Design.** 96 instances, ρ ∈ {0.003, 0.01, 0.03, 0.1} for the primary tests (ρ = 0 and 0.3 were also run), k ∈ {1, 4, 16, 64, 256, 1024}. For prediction, one history of routes and observations was generated per instance and fed to every belief, and each day the predictive marginals were scored against the true hidden states by log loss. Regret was measured in closed loop under Thompson sampling and under the greedy policy.

**Results.**

| Test | Ratio (1024 sweeps / 16 sweeps) | 95% CI | Pre-registered outcome |
|---|---|---|---|
| A1: predictive log loss | 0.894 | 0.889 to 0.899 | improvement of more than 5% supported |
| B1: Thompson sampling regret | 1.021 | 1.010 to 1.034 | worse |
| B1: greedy regret | 1.113 | 1.043 to 1.188 | worse |

Log loss fell steadily with log2 k and levelled off near k = 256. With 64 or more sweeps the Gibbs belief predicted better than the factored filter (ratio 0.90 at k = 1024). A smaller follow-up on a 16×16 grid, with 10 new instances (a number set beforehand from a separate tuning set), also found lower predictive log loss (0.861, CI 0.844 to 0.887). This check concerned prediction only. Greedy regret got worse with more sweeps when change was slow (ratio 1.63 at ρ = 0.003) and better when it was fast (0.83 at ρ = 0.1).

A third registered test (C1) concerned a method from earlier, unregistered work and is not discussed here; see the Q1 result note.

**Interpretation.** Better prediction did not give better decisions. As pre-registered for this outcome, prediction and decision results are reported separately. The later studies use the greedy policy only, so their results should not be read as applying to Thompson sampling.

## 5. Study EX1: sampling error as exploration (osf.io/g4q6c)

**Question.** Is the Q1 regret difference caused by the Monte Carlo error left in the 16-sweep estimate, which perturbs the greedy decision each day?

**Design.** 192 instances, ρ = 0.003 and 0.1. The belief and the chain are those of the 1024-sweep sampler in every arm; only the estimate used for the decision changes.

| Arm | Estimate used for the greedy decision |
|---|---|
| full mean | mean of all 1024 sweeps |
| one block | mean of one random block of 16 consecutive sweeps, the same block for all edges |
| per-edge blocks | a block drawn independently for each edge (removes the dependence between edges' errors) |
| scaled per-edge error | full mean plus c times the deviation of "per-edge blocks" from it, clipped to [0, 1]; c set on tuning seeds so that the chosen route differs from the full-mean route about as often as with "one block" |
| random routes | with probability ε, a route computed with the congestion probabilities replaced by independent uniform random numbers; ε set equal to the rate at which "one block" chose a route different from the full-mean route on tuning seeds |

**Results.**

| Hypothesis | Ratio | Interval | Result |
|---|---|---|---|
| H1 (primary), ρ = 0.003: one block / full mean, below 0.80 | 0.620 | 95%: 0.544 to 0.706 | supported |
| H1b, ρ = 0.1: one block / full mean, above 1 | 1.179 | 97.5%: 1.137 to 1.220 | supported |
| H2, ρ = 0.003: one block / per-edge blocks, below 0.95 | 0.896 | 97.5%: 0.799 to 1.001 | inconclusive |

The Q1 effect replicated on these instances (16-sweep chain / 1024-sweep chain 0.654 at ρ = 0.003). The reduction in regret in the one-block arm (0.620) was similar in size to that difference. Its error matched the 16-sweep chain's error in size, per-edge bias and neighbour correlation (registered checks).

Descriptive results: the scaled per-edge error did about as well as one block (0.985, 95% CI 0.905 to 1.073). Random routes at a similar rate did not help (mean regret 0.339 against 0.352 for the full mean and 0.218 for one block). At ρ = 0.1 the perturbation hurt.

**Interpretation.** The results suggest that perturbing the estimated route costs can improve greedy decisions when the environment changes slowly. They do not show that correlated errors are needed, and they do not establish which properties of the perturbation account for the improvement. We do not claim that p-bit hardware is needed.

## 6. Study EX2: setting the averaging window from observed cues (osf.io/fw8h2)

**Question.** EX1 showed that the right amount of sampling error depends on ρ. Can the agent set b each day from quantities it can observe?

**Tuning (not used for tests).** On tuning seeds we found the best fixed b at six ρ values (0.001, 0.003, 0.01, 0.03, 0.1, 0.3) and the best single fixed b over them (b* = 64). For ρ = 0.002 and 0.05, which were not on the tuning grid, log2 b was interpolated linearly in log ρ and rounded. The resulting table is 4, 8, 8, 64, 512, 512, 256, 1024 for the 8 evaluation ρ values. Four rules based on observed cues were tuned on a coarse and a fine grid. The selected rule uses an exponentially weighted moving average (half-life 100 days) of whether the route chosen on the 1024-sweep mean changed from the previous day; the cue is standardized with a mean and standard deviation measured on tuning seeds (fixed b = b*, true ρ in the belief) and mapped to log2 b by a linear function with two parameters, rounded to a power of two. In all EX2 arms the belief's prediction step uses the true ρ.

**Change of primary hypothesis before registration.** An earlier, unregistered version of the plan had a different primary hypothesis: that the rule recovers more than half of the table's gain over b*. After seeing results on seeds set aside for the power analysis, we made a secondary hypothesis of that plan (the rule beats b*) the primary one and registered it. This is disclosed in the registration. The nominal 5% error rate does not cover this choice, and the share of the table's gain recovered is reported below.

**Design.** 192 instances, 8 ρ, nine arms, 13,824 runs.

**Results.** Primary: rule / b* = 0.959 (95% CI 0.938 to 0.982), supported. The interval contains 0.95, so we do not claim a gain above 5%. The share of the table's gain recovered by the rule was 0.41 (0.20 to 0.62), inconclusive against one half. Three secondary non-inferiority tests (Holm correction) were all not supported. A bandit-over-bandits arm [Cheung, Simchi-Levi & Zhu 2019], which chooses b by EXP3 over blocks of days, was included descriptively and barely learned in 1000 days (0.978). Descriptively, the table had ratio 0.903 against b*. Per ρ, the rule was better than b* at the slowest and fastest ρ values and slightly worse at ρ = 0.03 and 0.05 (1.030, 1.013). The rule changed b on only 1% to 3% of days.

**Interpretation.** Because the belief uses the true ρ, an agent in this setting knows ρ and could use the table directly. The rule recovers part of that table's advantage without being told ρ. Its practical value can only be judged when ρ is unknown.

## 7. Study T1: the same rule with a wrong rate in the belief (osf.io/fk82v)

**Question.** If the belief's prediction step uses a fixed wrong value ρ̂ = 0.0151 (the geometric mean of the 8 ρ values), does the frozen rule still beat b*?

**Design.** 192 new instances, 8 ρ, six arms (rule, b*, two other fixed b, and the rule and b* with the true ρ), 9216 runs.

**Results.** Primary: rule / b* with ρ̂ = 1.046 (95% CI 1.033 to 1.059), not supported; the rule was worse. In the descriptive arms with the true ρ (not a registered test), the rule again had lower regret than b* (0.949, CI 0.931 to 0.968), consistent with EX2; the difference from EX2 was not distinguishable (exploratory). The point estimates suggest that the wrong ρ̂ hurt the rule (1.119 against the same rule with the true ρ) more than it hurt b* (1.015, CI 0.991 to 1.041, no clear change); the difference between the two was not tested. Under ρ̂, the share of days on which the rule changed b (0.016 to 0.023) and the share of the most frequent b (0.54 to 0.56) were nearly the same at every ρ, while with the true ρ they varied with ρ.

**Interpretation.** In this setting, the rule's gain depended on the belief having the right ρ. Two explanations fit the data and were not separated: with one fixed forgetting rate, route switching no longer reflects how fast the environment changes; or the cue's fixed standardization no longer fits.

## 8. Study T2a: estimating the rate of change online (osf.io/9ehyd)

**Question.** If the agent estimates ρ from its own noisy observations and uses the estimate both for the belief's forgetting and for looking up b in the table, does it beat the same estimated belief with fixed b*?

**Estimator.** For each edge, a two-state hidden Markov model with the belief's own approximation: between observations Δ days apart, the edge keeps its state with probability γ^Δ and is otherwise redrawn from its prior marginal; the emissions are the Gaussian travel-time observations. The forward log-likelihoods are summed over edges on a grid of 49 log-spaced ρ values on [0.0001, 3] with a log-uniform prior. Because summing over edges makes the posterior overconfident, the log-likelihood is divided by a temperature κ. The belief uses the posterior mean of γ; the table uses the posterior median of ρ. For the first 30 days b = b*.

**Tuning (not used for tests).** κ and a linear calibration of log ρ were fixed on 48 tuning seeds by a pre-set rule (κ = 8; log ρ = 1.231 + 0.978 log ρ̂, where ρ̂ is the raw grid value). The raw estimate was biased low, more so at fast ρ. After calibration a ρ-dependent bias remained (+1.03 to −0.65 in log ρ), and the 90% interval was not calibrated at every ρ. We think the bias comes from model mismatch: the estimator assumes a refresh draws from the edge's marginal, while the simulated dynamics draw from the conditional given the neighbours. This was not tested. The calibration was fitted at the 8 evaluation ρ values, the table was tuned at 6 of them and interpolated at the other 2, and the estimator's prior range was built from the same set. These choices limit how far the results can be generalized to rates outside this set. On those seeds, with κ = 1 and no calibration, the ratio of interest was already 0.905, so it is not clear that the frozen κ and calibration helped.

**Design.** 192 new instances, 8 ρ, six arms, 9216 runs.

| Arm | Belief's forgetting | Averaging window b |
|---|---|---|
| estimate + table | estimated | table at estimated median ρ |
| estimate + b* | estimated | 64 |
| estimate + true-ρ table | estimated | table at true ρ |
| posterior draw | one posterior draw of ρ per day | table at that draw |
| true ρ + table | true | table at true ρ |
| true ρ + b* | true | 64 |

**Primary result.** Estimate + table / estimate + b* = 0.962 (95% CI 0.948 to 0.977), supported. The interval contains 0.95, so a gain above 5% is not claimed.

| ρ | 0.001 | 0.002 | 0.003 | 0.01 | 0.03 | 0.05 | 0.1 | 0.3 |
|---|---|---|---|---|---|---|---|---|
| ratio | 1.064 | 0.966 | 0.997 | 0.983 | 0.955 | 0.924 | 0.928 | 0.892 |
| 95% CI | 1.017–1.112 | 0.917–1.016 | 0.955–1.041 | 0.957–1.010 | 0.930–0.982 | 0.902–0.947 | 0.907–0.949 | 0.874–0.910 |

The per-ρ intervals are descriptive and not corrected for multiplicity. They lie below 1 only from ρ = 0.03 up; at 0.002 to 0.01 there is no clear gain, and at 0.001 there is a loss.

**Descriptive results.**
- Cost of not knowing ρ: estimate + table / true ρ + table = 1.264 (1.228 to 1.304), from 1.62 at ρ = 0.001 to 0.995 at ρ = 0.3.
- With the true ρ the table beat b* again (0.876, CI 0.850 to 0.903; EX2: 0.903).
- Estimate + true-ρ table / estimate + b* = 0.983 (0.967 to 0.999), so part of the gain may come from true-ρ table entries; the arms are not an exact decomposition.
- At ρ = 0.001 the estimator picked b = 8 instead of 4 on every day from day 300 on, and even the true-ρ table entry lost to b* under the estimated belief (1.150). At ρ = 0.01 the true-ρ entry equals b*, so the gain there (per-ρ ratio 0.983) came from days when the estimate pointed to other entries. The gain is therefore not shown to come from choosing the right b for the true ρ.
- One posterior draw per day was worse than the median (1.047).
- Looking up b by interpolation in log ρ instead of the nearest table point made no clear difference (1.013, CI 0.992 to 1.033; 48 instances, run after the primary analysis).

**Deviation.** The registered descriptive analysis of prediction quality on edges observed or not observed the previous day was not computed by the frozen analysis script, although its documentation says it is. We computed it afterwards from the stored per-edge sums and label it post hoc: on both kinds of edge-days, next-day log loss was lower than with the prior alone, at every ρ.

**Interpretation.** In this 8×8 grid, with this estimator and table, estimating ρ and looking up b gave a small average gain over a fixed b under the same estimated belief. The gain came from the faster-changing settings, and it is not shown to come from choosing the window that suits the true ρ. Better estimation alone is not shown to close the 26% gap to knowing ρ, because the table and the error structure of the belief also seem to matter.

## 9. Summary

| Study | Registered question | Result |
|---|---|---|
| Q1 | more sweeps improve prediction | supported (0.894; 0.889 to 0.899) |
| Q1 | more sweeps improve regret | no; regret worse (TS 1.021; 1.010 to 1.034; greedy 1.113; 1.043 to 1.188) |
| EX1 | one 16-sweep block beats the full 1024-sweep mean at ρ = 0.003 | supported (0.620; 0.544 to 0.706) |
| EX1 | correlated errors beat per-edge errors at ρ = 0.003 | inconclusive (0.896; 97.5% CI 0.799 to 1.001) |
| EX2 | route-switching rule beats best fixed b (true ρ in belief; hypothesis chosen after power-analysis seeds) | supported (0.959; 0.938 to 0.982) |
| T1 | same rule with a wrong fixed ρ in belief beats fixed b | not supported, worse (1.046; 1.033 to 1.059) |
| T2a | online estimate of ρ for forgetting and table beats fixed b under the same estimated belief | supported (0.962; 0.948 to 0.977) |

Intervals are 95% unless stated. Across the five studies: in a changing environment, the Monte Carlo error left in a finite-sweep Gibbs estimate can improve a greedy policy when change is slow and hurt it when change is fast. Choosing the averaging window from an online estimate of the rate of change gave a small average gain here, but the gain is not shown to come from matching the window to the true rate. The gains in EX2 and T2a are a few percent, they depend on the set of ρ values, and they come from a single grid size and a single observation model.

## 10. Limitations

- The studies were sequential, each informed by the earlier results.
- One problem class: 8×8 grid, J = 1.2, one observation noise level, greedy routing. Only the Q1 prediction result was checked on 16×16.
- The ρ values used for the table (6 tuned, 2 interpolated), the calibration and the estimator's prior range are the same as in the evaluation.
- The point estimates of the gains in EX2 and T2a are about 4%, and both 95% intervals include 0.95, the 5% we set as the smallest effect of interest.
- EX2's primary hypothesis was chosen after seeing results on the power-analysis seeds (disclosed).
- All arms in EX2 to T2a run the same 1024-sweep chain, so no saving of computation is shown.
- No hardware was built or measured. Nothing here shows that p-bit hardware is needed or faster for this task.
- Reviews were by AI systems, not by domain experts.

## 11. Reproducing the results

Each study's job list, analysis script and frozen settings are in the repository at the commit named in its registration. The analysis commands are:

- Q1: `analyze_q1.py` (commit 2acb3de)
- EX1: `analyze_ex1.py` (commit c6abcff)
- EX2: `analyze_ex2_eval.py` (commit 36f746a)
- T1: `analyze_t1.py 192 2301 20000 20270101 0.9 4` (commit 542454b)
- T2a: `analyze_t2.py 192 2601 20000 20270201` (commit 4969de8)

A Google Colab notebook (`colab/dw_colab.ipynb`) reruns one saved evaluation run from each of EX1, EX2, T1 and T2a and checks that the regret matches exactly, reruns the T2a primary comparison on 8 seeds, and recomputes the registered analyses of EX1, EX2, T1 and T2a from the saved results. Q1 is not covered by the notebook.

## References

Aadit, N. A., Grimaldi, A., Carpentieri, M., Theogarajan, L., Martinis, J. M., Finocchio, G., & Camsari, K. Y. (2022). Massively parallel probabilistic computing with sparse Ising machines. Nature Electronics, 5, 460–468.

Bastani, H., Bayati, M., & Khosravi, K. (2021). Mostly exploration-free algorithms for contextual bandits. Management Science, 67(3), 1329–1349.

Behrens, T. E. J., Woolrich, M. W., Walton, M. E., & Rushworth, M. F. S. (2007). Learning the value of information in an uncertain world. Nature Neuroscience, 10, 1214–1221.

Camsari, K. Y., Faria, R., Sutton, B. M., & Datta, S. (2017). Stochastic p-bits for invertible logic. Physical Review X, 7, 031014.

Chen, W., Wang, Y., & Yuan, Y. (2013). Combinatorial multi-armed bandit: general framework and applications. In ICML.

Cheung, W. C., Simchi-Levi, D., & Zhu, R. (2019). Learning to optimize under non-stationarity. In AISTATS.

Choi, M. C. H., Wang, Y., & Wolfer, G. (2026). Geometry and factorization of multivariate Markov chains with applications to MCMC acceleration and approximate inference. SIAM/ASA Journal on Uncertainty Quantification, 14(4), 1934–1978. arXiv:2404.12589.

Garivier, A., & Moulines, E. (2011). On upper-confidence bound policies for switching bandit problems. In Algorithmic Learning Theory (ALT), 174–188.

Kalai, A., & Vempala, S. (2005). Efficient algorithms for online decision problems. Journal of Computer and System Sciences, 71(3), 291–307.

Kveton, B., Wen, Z., Ashkan, A., & Szepesvári, C. (2015). Tight regret bounds for stochastic combinatorial semi-bandits. In AISTATS.

Lieder, F., & Griffiths, T. L. (2020). Resource-rational analysis: understanding human cognition as the optimal use of limited computational resources. Behavioral and Brain Sciences, 43, e1.

Liu, Y., Van Roy, B., & Xu, K. (2023). Nonstationary bandit learning via predictive sampling. In AISTATS.

Phan, M., Abbasi-Yadkori, Y., & Domke, J. (2019). Thompson sampling and approximate inference. In NeurIPS.

Piray, P., & Daw, N. D. (2021). A model for learning based on the joint estimation of stochasticity and volatility. Nature Communications, 12, 6587.

Raj, V., & Kalyani, S. (2017). Taming non-stationary bandits: a Bayesian approach. arXiv:1707.09727.

Russell, S., & Wefald, E. (1991). Do the Right Thing: Studies in Limited Rationality. MIT Press.

Russo, D. J., Van Roy, B., Kazerouni, A., Osband, I., & Wen, Z. (2018). A tutorial on Thompson sampling. Foundations and Trends in Machine Learning, 11(1), 1–96.

Vul, E., Goodman, N., Griffiths, T. L., & Tenenbaum, J. B. (2014). One and done? Optimal decisions from very few samples. Cognitive Science, 38(4), 599–637.
