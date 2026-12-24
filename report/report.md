---
title: "Adaptive stopping for planning with a p-bit-inspired stochastic binary network in a changing gridworld: a stopping rule tested on unused maps, and an operation-count comparison with standard planners"
author: "Masaya Kato (independent researcher, ORCID 0009-0001-6803-654X)"
date: "December 2026"
---

**Status.** Technical report on software simulations (NumPy, CPU). No p-bit hardware was used, and no hardware speed or energy advantage is shown. Code, raw data and the plans written before each run are in this repository (`code/followup5`–`followup7`, `results/followup5`–`followup7`, `plans/`). The plans and result notes are Japanese working notes; this report is the English summary. The detailed write-ups of Follow-ups 5 and 6 are in the README.

## Abstract

We study a p-bit-inspired stochastic binary network that plans in a windy, changing gridworld while an agent moves through it, re-planning at every step from a warm start under a per-step deadline. We ask whether the network can decide how much to compute from its own time averages, and whether doing so is cheap compared with standard planners that use the same model.

(1) **Stopping.** A stopping rule (ELed) computes an expected-improvement-based proxy for the loss of the current action choice from the network's time averages, and stops when that proxy stabilizes. In the pre-registered confirmatory test (12 unused maps per size, 16×16 and 24×24), after a passage was blocked, ELed needed 0.34× and 0.27× as many stochastic-unit updates as our earlier per-state rule. The one-sided 95% upper bounds of the loss differences stayed below a pre-specified non-inferiority margin. Two earlier experiments on other maps, one exploratory and one with ELed as a comparison agent, showed similar update ratios. A corrected version (ELed2), evaluated on the same s22 maps, gave 0.27× and 0.22×. On a further set of unused maps, examined post hoc, it used 0.51× and 0.37× the counted operations. ELed2 has not had its own pre-registered confirmation. The margin is lenient in relative terms. With no change, ELed did not save updates and ELed2's savings were inconsistent; ELed2's total operation count exceeded that of the earlier rule, and a looser version of the earlier rule is far cheaper there.

(2) **Cost.** Against value iteration, prioritized sweeping, RTDP and LRTDP on the same transition table, the network used 1.8×10³ to 2.5×10⁴ times more counted operations (W1: arithmetic, comparisons, nonlinear functions, random draws and queue steps, each counted as one) than the cheapest observed standard-planner setting whose mean planning error (excess true-world regret relative to exact value iteration on the agent's model) was no greater than ELed2's (post hoc). The pre-registered comparison could be evaluated only on the no-change scenario: 6.8×10³ (16×16) and 2.5×10⁴ (24×24) times the cheapest standard planner. The gap mostly reflects the present implementation: every tick also computes action values exactly and evaluates the stopping rule, and the native stochastic-bit part is only 29% (16×16) and 38% (24×24) of the counted operations.

(3) **Count-based variants.** Replacing those exact computations with counts of bit outcomes kept the planning error only when the stopping decision alone was replaced. Replacing action selection as well raised the planning error by one to two orders of magnitude, even after one round of corrections (development maps).

(4) **Break-even energy.** Under an assumed 45 nm energy table, the network would match the cheapest standard planner only if everything except the native stochastic-bit operations were free and one such operation cost at most about 0.1–7 fJ (the range spans float and 16-bit integer scenarios). When the remaining arithmetic is counted, this implementation does not break even under the assumed table at any value of that energy.

All results come from one small family of gridworlds with a small tabular model, where exact planning is cheap. They show where the present design does not pay off. They are not evidence about p-bit hardware in general, nor about large planning problems.

## 1. Introduction

A p-bit (probabilistic bit) is a binary unit that switches at random with an input-dependent probability. Coupled p-bits can sample from Boltzmann-like distributions, and hardware proposals promise many such units in parallel at low energy (Camsari et al. 2017; Borders et al. 2019; Aadit et al. 2022). The broader motivation is to use p-bits for the slow, model-based planning part of an agent, so that how long to plan is set by the planner's own state, not fixed externally. This report covers the experiments in which an agent plans while acting in a maze that changes partway (repository Follow-ups 5 to 7, experiments s16–s24).

We address two questions:

- **Q1 (stopping).** Can the network decide when to stop computing from its own time averages (values, their noise, rollout occupancy), without externally specified per-state accuracy thresholds, and still act about as well as a rule with a hand-set accuracy? Global parameters and the deadline are still set externally.
- **Q2 (cost).** If so, does it need fewer operations than standard planners that use the same model? If not, what would a native p-bit operation have to cost for it to break even?

Before each experiment we wrote the plan and the decision criteria, and only then looked at the results. Analyses added afterwards are marked as post hoc.

## 2. Related work

**Stopping and convergence tests.** Our first rules (Follow-ups 4 and 5) compared per-state value changes or the estimated remaining drift with a fraction of the value. This is close to residual-based stopping in value iteration and to labeling solved states in LRTDP (Bonet & Geffner 2003) and BRTDP (McMahan et al. 2005). Stopping when a stochastic estimate stabilizes relates to convergence detection in stochastic approximation (Pflug 1990; Chee & Toulis 2018) and to fixed-width stopping in MCMC (Jones et al. 2006; Flegal et al. 2008). Our rule is inspired by rational metareasoning, which weighs how much the current choice might lose against the cost of further computation (Russell & Wefald 1991; Lieder & Griffiths 2017). It does not compute the value of computation; it uses the stability of a loss proxy as a stopping signal. The expected-improvement expression is adapted from Bayesian optimization (Jones et al. 1998); its assumptions there (a Gaussian posterior over an objective) are not shown to hold for our estimates. The MCMC and stochastic-approximation works above are methodological background, not a justification of our rule: the network's time averages are not ordinary MCMC estimators, since the updates are coupled, action-gated and the model changes over time.

**Standard planners.** Our baselines are value iteration (Jacobi and Gauss–Seidel), prioritized sweeping (Moore & Atkeson 1993), RTDP (Barto et al. 1995), LRTDP (Bonet & Geffner 2003), and, as related sampling-based planners, sparse sampling (Kearns et al. 2002) and rollout algorithms (Bertsekas et al. 1997). For a newly revealed obstacle, incremental heuristic search such as LPA* and D* Lite (Koenig & Likhachev 2002) is the standard tool for replanning in deterministic graphs; our setting is stochastic, so we compared with the MDP planners above, which use the same table as our network.

**Planning and control with stochastic binary units.** Free-energy-based reinforcement learning with Boltzmann machines (Sallans & Hinton 2004), planning as probabilistic inference (Toussaint & Storkey 2006; Levine 2018), Ising machines for model-predictive path-integral control (Werthen-Brabants & Simoens 2025), neuromorphic random walks for Markov chains (Severa et al. 2018; Smith et al. 2022), and p-bit annealers and their update costs (Aadit et al. 2022; Onizawa & Hanyu, arXiv:2604.01564). Computing with bit-stream counts is stochastic computing (Gaines 1969; survey: Alaghi & Hayes 2013), whose accuracy is limited by bit-stream length, a trade-off related to the selection noise observed in Section 6. It has also been applied to deep reinforcement learning hardware (Li et al. 2017, arXiv:1710.03792). In s24, double estimation follows van Hasselt (2010).

**Positioning.** Each component exists. In the literature we reviewed, we did not find a study that lets a p-bit-inspired network set its own per-step compute budget from its time averages while re-planning in a changing environment, and then compares the result in counted operations with standard planners on the same model. This is a limited literature observation, not a claim of priority. The main contribution is the measured outcome, including where it fails.

## 3. Setting and network

**Environment.** Gridworlds inspired by Windy Gridworld (16×16 and 24×24, 15% obstacles) with stochastic wind displacements at six levels, generated from seeds. A problem is a start and a goal whose first shortest path (breadth-first search with a fixed neighbour order, so ties are broken deterministically; wind ignored) has length at least $n$; start and goal are drawn from the problem's seed. The world changes at a fixed step on a fixed cell two thirds along that path. Scenarios: a *blocked passage* (a 3×3 block of obstacle cells that becomes visible once it enters the agent's 5×5 view), *no change*, and, in some runs, a *weak change* that hardly alters the best actions. The only reward is 1 at the goal, with discount $\gamma=1-1/(2n)$ for an $n\times n$ map.

**The agent's model.** The agent starts from the true initial map, so the task is adaptation to change, not learning the map. Obstacles are updated from the agent's view. Wind is a per-cell belief over levels, updated from where the agent was carried with a change-point filter of the Bayes-Factor-Surprise form (Liakoni et al. 2021). Planning uses the resulting transition table $\hat P$.

**Network.** Each state $s$ holds $K=n$ binary units $w_k(s)$, $k=1,\dots,K$, called replicas in the README: parallel copies with separate random draws that give $K$ samples per tick. They are not independent of each other in general, because they read the same successor units and share the action chosen at $s$. At each tick the action at $s$ is drawn from a softmax over $Q_t(s,a)=\sum_j\hat P(j\mid s,a)\,m_t(j)$ at a per-state temperature $T_s$, half the nominal standard error of the state's time-averaged action inputs (with a floor of $1/(Kn_s)$ in the variance, so it is never zero; README, Follow-up 3). Each non-goal unit is then set to 1 with probability

$$\Pr[w_k(s)=1]=\gamma\sum_j \hat P\big(j\mid s,a_t(s)\big)\,w_k(j).$$

Goal units are clamped to 1, which encodes the reward of 1 at the goal; so $m$ estimates a discounted probability of reaching the goal. If the softmax policy were held fixed at $\pi$, the expected update would have the policy-evaluation fixed point $V^\pi(s)=\gamma\sum_a\pi(a\mid s)\sum_j\hat P(j\mid s,a)V^\pi(j)$, with $V^\pi=1$ at the goal. In the implementation the policy is computed from the current averages and changes with them, so a stationary point, if one exists, would have to satisfy the nonlinear self-consistency condition $V=\gamma P^{\pi_{V,T}}V$, where $\pi_{V,T}$ is the softmax policy induced by $V$ itself and by the state-dependent temperatures $T$ (which depend on the averaging lengths and uncertainty estimates). The temperature shrinks as the averaging length grows, but the averaging length is capped and the variance has a floor, so the temperature stays positive. The optimal value $V(s)=\gamma\max_a\sum_j\hat P(j\mid s,a)V(j)$, which exact value iteration (`vi_disc`, same boundary condition) computes, is the reference benchmark; the finite-temperature dynamics need not converge to it, and we make no convergence claim. The action the agent actually takes is read greedily from the values, not sampled. The time averages of the units, $m_t(s)$, act as value estimates. Their averaging length grows over time and is reset by a jump test or by a detected change. Rollouts on the model give state occupancies $o_s$. We call it a *p-bit-inspired stochastic binary network*. The update is a Bernoulli draw with a probability given by a discounted, transition-weighted sum of successor units, not the sigmoid response of a conventional p-bit, and the couplings are directed and gated by the action. So it has no guaranteed energy function, we do not claim that it samples a Boltzmann distribution, and we do not claim that it maps directly onto an ordinary p-bit array; action gating and time averaging would need extra circuitry. The exact update equations are in the README (Follow-ups 3 and 5).

**Interleaved planning and acting.** Before the first step the network warms up until the Follow-up 5 rule stops it. At every agent step it continues from its current state (warm start) for at most $8n$ synchronous ticks, then the agent takes the greedy action. **Loss** is the mean regret, against the true-world optimal $Q$, of the actions taken after the change. **Planning error** (s23–s24) is the excess true-world regret relative to model-based value iteration: the loss minus the loss of exact value iteration on the agent's own table (vi_model: iterated until the largest change is below 10⁻⁶, at most 2000 sweeps; its cost is not counted). It separates planning quality from the error of the agent's model, but it is not an error against the model's optimal values. It can be negative, because vi_model is optimal for the agent's imperfect model, and a slightly different action can happen to do better in the true world.

## 4. Q1: a stopping rule based on the network's own loss proxy (s18–s23)

**Rule.** At every tick, ELed reads $Q_m(s,a)=\sum_j P(j\mid s,a)m_j$ and propagates a correction $\Delta$ from downstream along the greedy action. It forms corrected values $Q_2$ with an uncertainty proxy $V_Q$. For each state it computes the Gaussian expected improvement of the best alternative over the chosen action, $\mathrm{EI}_s=g_s\Phi(g_s/\sigma_s)+\sigma_s\varphi(g_s/\sigma_s)$, and averages it with occupancy weights, $L_t=\sum_s w_s\mathrm{EI}_s$. We use $L_t$ as a proxy for the action-selection loss. It is not shown to be an unbiased estimate of the actual regret, and its relation to regret is empirical, not guaranteed. It stops when $|L_t-L_{t-\tau_0}|\le \mathrm{sd}(\Delta L)\sqrt{\tau_0}$, with $\tau_0=20$ as in earlier follow-ups. There is no per-state threshold and no threshold on $L$ itself. The full equations and their approximations are in the README (Follow-up 6). ELed2 (s23) fixes two problems found by checking the code. $Q_2$ lacked the factor $\gamma$ that $V_Q$ carried, which biased the calibration. The variance of the gap also counted shared successor states twice; it now uses $\gamma^2\sum_j(P_{c}-P_{r})_j^2V_j$. This removes the double counting but keeps a diagonal approximation: covariances between successor estimates, which exist because the units are coupled, are ignored. So $V_Q$ is an uncertainty proxy, not a calibrated variance (see the calibration below).

**How the rule was arrived at.** Before this rule, allocating updates per state did not hold up on new maps: priority-based allocation (s18, stages 1–2) failed, and in the budget-free version (s19) the occupancy factor alone carried the gain. The expected-loss stopping rule was selected in an exploratory run (s20). In s21 the pre-registered main agent was the simplest form (ELs, without the propagated correction), which failed at 16×16; ELed ran there as a comparison agent. ELed was then fixed as the main agent before the confirmatory run (s22).

**Results (blocked passage, relative to the Follow-up 5 rule S17 with $\delta=2.5\%$).** Pre-specified criterion: one-sided 95% upper bound of the update ratio below 0.9, and of the loss difference at most 0.0005. Comparisons are paired by map: problems and repeated runs are averaged within a map, and the 12 maps are resampled (percentile bootstrap, 2000 resamples). The bounds therefore reflect map-to-map variation, with network randomness nested inside maps. The table shows only ELed and ELed2; s18 and s19 are summarized above.

| Experiment | Maps | Role | Updates 16×16 | Loss diff. upper bound 16×16 | Updates 24×24 | Loss diff. upper bound 24×24 |
|---|---|---|---|---|---|---|
| s20, ELed | 149–160 | exploratory | 0.33 | +0.00004 | 0.27 | +0.00007 |
| s21, ELed | 161–172 | comparison agent | 0.32 | +0.00010 | 0.24 | +0.00009 |
| s22, ELed | 173–184 | **pre-registered main** | 0.34 (ub 0.37) | +0.00008 | 0.27 (ub 0.29) | +0.00015 |
| s23, ELed2 | 173–184 (reused) | evaluation of the fix on the s22 maps | 0.27 (ub 0.28) | +0.00019 | 0.22 (ub 0.25) | +0.00009 |

Ticks fell by the same ratio, because both rules update every state at every tick. On the newer unused maps 185–196 (s23 stage 3, one run per problem, post hoc), ELed2 used 0.51× (16×16) and 0.37× (24×24) the counted operations (W1, Section 5) of S17 on the blocked passage. Operation counts include the stopping-rule computation, which update counts do not, so the two ratios are not directly comparable.

**Limits of Q1.**

- The margin 0.0005 is larger than S17's own loss (0.00043 and 0.00015), so it is lenient in relative terms. In s22 at 24×24, a relative loss increase of up to about 2× is not ruled out (post hoc ratio analysis; upper bound 2.11).
- With no change, ELed did not save updates (0.89–1.16× S17, s22). On the same reused maps ELed2 used 0.92× and 0.64× the updates of S17, while S17 with a looser $\delta=5\%$ used only 0.06–0.25×. Counting operations, including the stopping rule, ELed2 used 1.3× and 1.8× those of S17 on the no-change scenario of the new maps 185–196.
- The noise estimate is poorly calibrated. At stopping, $z=(\text{gap computed exactly on the model}-g_s)/\sigma_s$, for the action pair used, has mean 0.00 to +0.08 (ELed: +0.20 to +0.45, the bias that the $\gamma$ fix removed) and standard deviation 0.07–0.39 against the ideal 1 (development maps 101–112), which is consistent with a substantial overestimate of the uncertainty. This is a scale diagnostic measured at stopping and for the chosen action pair, so it is conditional on the decision and stopping process; it is not a full calibration test. The AR(1) autocorrelation inflation accounts for only part of this. The rule should therefore be read as an empirical stopping heuristic, not as a calibrated estimate of decision regret.
- The s23 evaluation reused the s22 maps, so it is not a new confirmatory test of ELed2.
- Global constants ($\tau_0$, the deadline $8n$, the warm-up $\delta$) are still set externally.

## 5. Q2: comparison with standard planners on the same model (s23 stage 3)

**Protocol.** Pre-registered (plan written before the run), then run at a reduced scale agreed before the main run; deviations are listed below. Unused maps 185–196, 16×16 and 24×24, blocked passage and no change, one run per problem. Standard planners re-plan at every step on the agent's table, starting from the previous values. VI (Jacobi and Gauss–Seidel), prioritized sweeping and LRTDP used stopping parameters 0.05, 0.0125 and 0.003, and RTDP used 2, 8 and 32 trials per step. Costs are operation counts by category (multiplications, additions, comparisons, nonlinear functions, random draws, priority-queue steps; memory bytes reported separately), derived from the sizes the code touches (conventions in the Appendix). Costs are counted after the change for every method; the shared warm-up is excluded. **W1** weights every operation as 1. **W2** weights nonlinear functions 20 and random draws 10, a rough CPU-effort guess fixed before the run, not a hardware model. Stopping tests and the work needed when the table changes (re-seeding, predecessor lists, LRTDP unlabeling) are counted for every method.

**Protocol deviations and implementation corrections.**

- *Reduced scale*, to fit the compute available: the blocked passage was run once per problem instead of twice; stopping parameters were cut from 7 to 3 values per planner and RTDP settings from 8 to 3; two variants (LRTDP with reachability-limited unlabeling, a fixed-deadline network) and the parallelism and component-level hardware views were dropped. Most cuts were agreed before the main run. Two were made during it because the runs were too slow: the smallest stopping parameter (10⁻⁶, used to check that the planners reproduce exact value iteration, kept for the first 6 maps) and the largest RTDP setting. The reported comparisons use only the settings run on all maps. The number of maps (12 per size) was kept.
- *Corrections on the standard side*, made while the runs were in progress and before the comparison was summarized: prioritized sweeping had queued duplicate entries (its memory grew without bound), so it was rewritten with one entry per state and lazy deletion; and the work needed when the table changes had not been counted. All standard planners were re-run with the corrected code, and only those results are reported. Hypotheses, targets and settings were not changed.

**Pre-registered result.** The accuracy target was mean regret after the change at most $\varepsilon_R=0.0005$ on at least 90% of maps. On the blocked passage no method reached it, not even vi_model, because the loss there was set by the error of the agent's model, not by planning. The pre-registered ratio could therefore be computed only for the no-change scenario. The plan defined the reference as the cheapest of VI, prioritized sweeping and LRTDP, and asked for RTDP as a separate ratio. There, ELed2 used 6.8×10³ times the W1 operations of that reference at 16×16 (one-sided 95% bounds 6.0×10³ and 7.6×10³; map bootstrap), and 2.5×10⁴ (2.1×10⁴ and 2.9×10⁴) at 24×24. Against RTDP the ratios were 1.5×10³ and 3.8×10³. With W2 they were 7.3×10³ and 2.6×10⁴ (RTDP: 1.6×10³ and 4.0×10³).

**Post hoc view (planning error).** Table 2 and Fig. 1 compare each method's planning error with its cost. From all tested settings of all four standard planners (RTDP included) we selected, after seeing the results, the cheapest setting whose mean planning error was no larger than ELed2's; it was prioritized sweeping in every condition. This is a descriptive comparison, not a pre-registered test, and equal means do not show statistically equivalent accuracy. The intervals are pointwise for the selected settings and are not adjusted for selection among settings on the same maps, so the comparison may be optimistic for the selected planner. Intervals are percentile-bootstrap 95% intervals over the 12 maps; the selection used the unrounded means.

| Condition | ELed2 planning error [95% CI] | ELed2 W1 | Cheapest standard planner | Its planning error [95% CI] | Its W1 | Ratio | Ratio, native part free |
|---|---|---|---|---|---|---|---|
| 16×16 blocked | 2.0×10⁻⁴ [5.6×10⁻⁵, 3.6×10⁻⁴] | 8.8×10⁸ | PS 0.0125 | 8.4×10⁻⁵ [−1.6×10⁻⁴, 3.0×10⁻⁴] | 4.9×10⁵ | 1.8×10³ | 1.3×10³ |
| 24×24 blocked | 7.5×10⁻⁵ [−3.6×10⁻⁵, 1.9×10⁻⁴] | 4.5×10⁹ | PS 0.0125 | −1.2×10⁻⁵ [−6.8×10⁻⁵, 2.9×10⁻⁵] | 7.5×10⁵ | 6.1×10³ | 3.7×10³ |
| 16×16 no change | 5.2×10⁻⁶ [0, 1.6×10⁻⁵] | 6.4×10⁸ | PS 0.05 | 5.2×10⁻⁶ [0, 1.6×10⁻⁵] | 9.5×10⁴ | 6.8×10³ | 4.8×10³ |
| 24×24 no change | 7.8×10⁻⁷ [0, 1.9×10⁻⁶] | 5.1×10⁹ | PS 0.003 | 0 (all 12 maps) | 2.1×10⁵ | 2.5×10⁴ | 1.5×10⁴ |

![](fig1_error_vs_ops.png)

*Fig. 1. Planning error (loss minus the loss of exact value iteration on the agent's table) against W1 operations after the change, new maps 185–196, mean over 12 maps. Cost axis logarithmic; error axis symmetric-logarithmic (linear between −10⁻⁵ and 10⁻⁵), so zero and negative errors keep their sign. Negative values are explained in Section 3.*

**Source of the gap.** In the present network every tick computes $Q_m$ exactly for all states and actions, evaluates the stopping rule, and maintains the averages. The native stochastic-bit part, meaning the replica multiply-accumulates and the bit decisions, is 29% (16×16) and 38% (24×24) of ELed2's W1 counted operations on these maps (both scenarios; a share of counted operations, not of energy); this identifies the surrounding exact arithmetic as the bottleneck of the present design. With no change, the standard planners do almost nothing, while the network keeps sampling every state.

## 6. Count-based variants (s24, development maps)

To remove the exact computations, we replaced parts of ELed2 with operations on counts of bit outcomes:

- **Ra:** each action gets its own $K$ replica bits, and the action with the most units in state 1 is chosen.
- **Ram:** Ra plus integer counters for the averages.
- **Rs:** stop when the decisions at visited states have not changed for $\tau_0$ ticks.
- **Rall:** all of these, plus a squared binomial-variance test for change detection.

After Rall did not meet its pre-specified criterion, we tried one round of corrections, decided in advance to be the only one. **Rad** adds double estimation (separate bits choose the action and supply its value; van Hasselt 2010). **Rall2** is Rall plus double estimation, plus excluding states whose count gap is within binomial noise from the stopping decision, plus sampling all actions only at states whose decision is unstable. Pre-specified criterion: the one-sided 95% upper bound of the planning error at most ELed2's error + 0.0005. Development maps 101–106 (reduced from 12 to 6 maps to save time, because the differences were large).

![](fig2_count_variants.png)

*Fig. 2. Planning error (left) and W1 operations relative to ELed2 (right) of the count-based variants, development maps 101–106, mean over 6 maps.*

- **Replacing only the stopping decision (Rs)** kept the planning error close to ELed2's (+0.00001 to +0.00038). However, 28–50% of steps ran to the deadline, and the cost was 1.0–2.0× ELed2.
- **Choosing actions by counts of 1s (Ra)** raised the planning error to about +0.0025 in every condition, more than ten times ELed2's, and the cost rose to 1.9–2.7×, because all actions are sampled.
- **All replacements (Rall)**: error +0.011 to +0.016, cost 9–19×, nearly every step to the deadline.
- **After the corrections (Rall2)**: error +0.0015 to +0.0077, which is 1/2 to 1/10 of Rall's. The cost fell to 0.4–0.7× ELed2, and no step ran to the deadline. It still did not meet the pre-specified criterion. Double estimation appeared to help on one development map, but this was not reproduced across the six maps (Rad's error was at or above Ra's in three of four conditions; Fig. 2).
- **Interpretation (hypothesis, untested).** The original network selects actions from long time averages, so selection sharpens as the averages lengthen. Selecting from the counts of a single tick keeps a selection noise that does not shrink over time. Accumulating per-action counts over time is a candidate for future work.

The integer (16-bit) versions of VI and prioritized sweeping and the model-based rollout planner were implemented but not run, because the new-map stage of s24 was not started. The 16-bit numbers in Section 7 are therefore an energy re-weighting of the float planners' operation counts, not runs of 16-bit planners.

## 7. Break-even energy under an assumed model

This section is a post hoc sensitivity calculation. We asked what energy $e_b$ per native stochastic-bit operation (one multiply-accumulate step of a replica field, or one bit decision; in a device the randomness would come from physical noise, while in our simulation it costs a pseudo-random draw) would let ELed2 match the cheapest standard planner of Table 2 on the s23 new maps. Energies per operation are from Horowitz (ISSCC 2014, 45 nm): 32-bit float add 0.9 pJ, multiply 3.7 pJ, 32-bit integer add 0.1 pJ, multiply 3.1 pJ, and 8 KB SRAM access 10 pJ per 64 bits (5 pJ per 32 bits). We set the 16-bit integer values to half the 32-bit ones; this is our assumption. A nonlinear function (exp, log, sqrt, erf, and also division, which the counts do not separate) counts as 20 float additions; this is a crude assumption, especially for division. A random draw counts as 10 integer additions, a comparison or a priority-queue step as one 32-bit integer addition, and memory traffic (level 3) as 1.25 pJ per byte read or written (the 8 KB SRAM figure, scaled linearly with bytes). The network's energy is $E=N_\text{native}\,e_b+E_\text{rest}$, and the standard planner's energy is computed from its operation counts with the same table; the break-even $e_b$ solves $E=E_\text{standard}$. Only the operation counts are measured (by counting); every energy is an assumption. Three levels (per-condition values in the second table):

| Level | What is counted for ELed2 | Break-even $e_b$ |
|---|---|---|
| 1 | only the native operations, at $e_b$; everything else free | 0.3–6.6 fJ against float standard planners, 0.1–3.0 fJ in the 16-bit sensitivity scenario (about 1/500 to 1/30,000 of a float multiply) |
| 2 | plus all other arithmetic, comparisons and random draws | none: the rest alone costs more than the whole standard planner |
| 3 | plus memory traffic | none |

| Condition | Cheapest standard planner | Its energy, float / 16-bit (pJ, arithmetic only) | ELed2 native operations | Break-even $e_b$, float / 16-bit (fJ) |
|---|---|---|---|---|
| 16×16 blocked | PS 0.0125 | 8.5×10⁵ / 3.8×10⁵ | 1.3×10⁸ | 6.6 / 3.0 |
| 24×24 blocked | PS 0.0125 | 1.1×10⁶ / 4.3×10⁵ | 8.7×10⁸ | 1.3 / 0.50 |
| 16×16 no change | PS 0.05 | 1.4×10⁵ / 5.1×10⁴ | 9.4×10⁷ | 1.5 / 0.54 |
| 24×24 no change | PS 0.003 | 2.9×10⁵ / 1.1×10⁵ | 9.9×10⁸ | 0.30 / 0.11 |

This is a sensitivity calculation on an assumed model. We did not compare $e_b$ with measured energies of p-bit devices, and we make no claim about whether devices reach it. Within this implementation and this assumed table, the calculation shows that most of the cost lies outside the native part, so a cheaper stochastic bit alone would not close the gap.

## 8. Limitations and what is not shown

- One family of small gridworlds with a tabular model, two sizes, 12 maps per condition (6 on development maps in s24). Exact planning is cheap here, a setting that favors exact methods over sampling-based ones.
- Software simulation only, with synchronous updates of all units; physical p-bit networks typically update asynchronously or in graph-colored blocks. Operation counts are derived from the code's structure, not measured on hardware, and are not a speed comparison. Parallel width (all states update in one tick) was not credited in the cost.
- Pre-registered criteria that were **not met**:
  - s18 stages 1–2 and the s19 comparison with uniform allocation.
  - The s21 main agent (ELs) at 16×16.
  - The s22/s23 secondary criteria on the no-change scenario.
  - B0/B1 of s23 on the blocked passage (not definable).
  - The s24 criterion on planning error (not met before or after the corrections).
- Several analyses are post hoc: the relative loss ratio in s22, the planning-error view of s23 (including the choice of the cheapest qualifying planner), the ELed2 results on maps 185–196, and the s24 break-even table.
- The ELed implementation used in s20–s22 contains the $\gamma$ inconsistency described in the README. ELed2 fixes it but has no pre-registered confirmation of its own; that remains future work.
- Maps are independently generated (12 per size), and the bootstrap resamples maps; its coverage with 12 maps is uncertain. In s23 stage 3 each problem was run once, so the intervals do not separate network randomness from map variation.
- The experiments test whether this implementation is competitive where exact tabular planning is cheap. They do not test whether stochastic binary networks help when the state space is too large for tabular planning.

## 9. Outlook

On a small tabular maze, the network competes with exact methods that are already cheap, and in its present form it loses by three to four orders of magnitude in counted operations. Two directions follow, neither tested here:

1. Remove the exact per-tick computations without losing selection accuracy, for example with time-accumulated per-action counts.
2. Move to problems where standard planners cannot enumerate the state space or must satisfy many constraints at once. Whether massively parallel sampling helps there is a research hypothesis, not a result of this report.

The idea of stopping when a loss proxy stabilizes is not specific to the maze. The present ELed formula, however, sums over all states and actions, so large state spaces would need a sampled or local version of it.

## Appendix: operation-counting conventions

- Counts come from `code/followup7/ops23.py`, per call, from the array sizes the code touches. Only transition entries with $p>0$ are counted, for every method.
- Categories: multiplications, additions, comparisons (including argmax and sorting steps), nonlinear functions (exp, log, sqrt, erf, division), uniform random draws, priority-queue sift steps; bytes read and written are counted separately and not added to W1/W2.
- A multiply-accumulate is one multiplication plus one addition. One Bernoulli decision is one random draw plus one comparison.
- Network: action-value computation, the action softmax and draw, replica fields, new bits, time averages, the jump test, rollouts and occupancy, the read-out, and the stopping rule (ELed2: residual, propagated correction and its variance, expected improvement, the occupancy-weighted sum and the window test).
- Standard planners: backups, residuals and stopping tests, priority-queue operations, trial simulation (RTDP, LRTDP), labeling checks, and the work when the table changes (re-checking changed rows, updating predecessor lists, unlabeling).
- The native part (`pb_mac`, `pb_flip`) is the replica multiply-accumulates and the bit decisions.

## Reproduce

Python 3 with NumPy only (matplotlib for the figures). The raw per-episode results are in `results/followup7/*.tgz`; the summary scripts recompute the tables from them.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # needed to reproduce our numbers: multi-threaded BLAS changes the floating-point results
cd results/followup7
cat s23_stage3_pre_*.txt s23_stage3_posthoc_*.txt   # Section 5 tables (summaries of s23_stage3_raw.tgz)
cat s24_fix_summary.txt s24_breakeven.txt           # Sections 6-7
cd ../../report && python make_figures_report.py    # figures; parses the summaries above (needs matplotlib)
```

Runs: `code/followup6/s19.py` (episodes and agents; `--agents ELed2,PSm_0.0125,...`), `code/followup7/planners23.py` (standard planners), `code/followup7/ops23.py` (operation counting), `code/followup7/s24.py` (count-based variants and the energy model), `code/followup7/analyze23_s3.py`, `analyze23_s3b.py` and `breakeven24.py` (summaries). The commands for Follow-up 6 are in the README.

## References

- Aadit, N. A. et al. (2022). Massively parallel probabilistic computing with sparse Ising machines. *Nature Electronics* 5, 460–468.
- Alaghi, A., & Hayes, J. P. (2013). Survey of stochastic computing. *ACM Transactions on Embedded Computing Systems* 12(2s), 92.
- Barto, A. G., Bradtke, S. J., & Singh, S. P. (1995). Learning to act using real-time dynamic programming. *Artificial Intelligence* 72, 81–138.
- Bonet, B., & Geffner, H. (2003). Labeled RTDP: Improving the convergence of real-time dynamic programming. *ICAPS*.
- Bertsekas, D. P., Tsitsiklis, J. N., & Wu, C. (1997). Rollout algorithms for combinatorial optimization. *Journal of Heuristics* 3, 245–262.
- Borders, W. A. et al. (2019). Integer factorization using stochastic magnetic tunnel junctions. *Nature* 573, 390–393.
- Camsari, K. Y., Faria, R., Sutton, B. M., & Datta, S. (2017). Stochastic p-bits for invertible logic. *Physical Review X* 7, 031014.
- Chee, J., & Toulis, P. (2018). Convergence diagnostics for stochastic gradient descent with constant learning rate. *AISTATS*, 1476–1485. arXiv:1710.06382.
- Flegal, J. M., Haran, M., & Jones, G. L. (2008). Markov chain Monte Carlo: Can we trust the third significant figure? *Statistical Science* 23, 250–260.
- Gaines, B. R. (1969). Stochastic computing systems. *Advances in Information Systems Science* 2, 37–172.
- Horowitz, M. (2014). Computing's energy problem (and what we can do about it). *ISSCC*.
- Jones, D. R., Schonlau, M., & Welch, W. J. (1998). Efficient global optimization of expensive black-box functions. *Journal of Global Optimization* 13, 455–492.
- Jones, G. L., Haran, M., Caffo, B. S., & Neath, R. (2006). Fixed-width output analysis for Markov chain Monte Carlo. *JASA* 101, 1537–1547.
- Kearns, M., Mansour, Y., & Ng, A. Y. (2002). A sparse sampling algorithm for near-optimal planning in large Markov decision processes. *Machine Learning* 49, 193–208.
- Koenig, S., & Likhachev, M. (2002). D* Lite. *AAAI*.
- Levine, S. (2018). Reinforcement learning and control as probabilistic inference. arXiv:1805.00909.
- Li, Z. et al. (2017). Towards hardware deep reinforcement learning with stochastic computing. arXiv:1710.03792.
- Liakoni, V., Modirshanechi, A., Gerstner, W., & Brea, J. (2021). Learning in volatile environments with the Bayes factor surprise. *Neural Computation* 33(2), 269–340.
- Lieder, F., & Griffiths, T. L. (2017). Strategy selection as rational metareasoning. *Psychological Review* 124, 762–794.
- McMahan, H. B., Likhachev, M., & Gordon, G. J. (2005). Bounded real-time dynamic programming. *ICML*.
- Moore, A. W., & Atkeson, C. G. (1993). Prioritized sweeping. *Machine Learning* 13, 103–130.
- Onizawa, N., & Hanyu, T. (2026). A unified performance-cost landscape of parallel p-bit Ising machines based on update dynamics. arXiv preprint arXiv:2604.01564.
- Pflug, G. Ch. (1990). Non-asymptotic confidence bounds for stochastic approximation algorithms with constant step size. *Monatshefte für Mathematik* 110, 297–314.
- Russell, S., & Wefald, E. (1991). Principles of metareasoning. *Artificial Intelligence* 49, 361–395.
- Sallans, B., & Hinton, G. E. (2004). Reinforcement learning with factored states and actions. *JMLR* 5, 1063–1088.
- Severa, W., Lehoucq, R., Parekh, O., & Aimone, J. B. (2018). Spiking neural algorithms for Markov process random walk. *IJCNN*. arXiv:1805.00509.
- Smith, J. D. et al. (2022). Neuromorphic scaling advantages for energy-efficient random walk computations. *Nature Electronics* 5, 102–112. arXiv:2107.13057.
- Toussaint, M., & Storkey, A. (2006). Probabilistic inference for solving discrete and continuous state Markov decision processes. *ICML*.
- van Hasselt, H. (2010). Double Q-learning. *NeurIPS*.
- Werthen-Brabants, L., & Simoens, P. (2025). Ising machines for model predictive path integral-based optimal control. arXiv preprint arXiv:2512.15533.
