---
title: "Self-stopping planning with a p-bit-style stochastic binary network in a changing gridworld: a stopping rule replicated on unused maps, and an operation-count comparison with standard planners"
author: "Masaya Kato (independent researcher, ORCID 0009-0001-6803-654X)"
date: "December 2026"
---

**Status.** Technical report on software simulations (NumPy, CPU). No p-bit hardware was used, and no hardware speed or energy advantage is shown. Code, raw data and the plans written before each run are in this repository (`code/followup5`–`followup7`, `results/followup5`–`followup7`, `plans/`). The plans and result notes are Japanese working notes; this report is the English summary. The detailed write-ups of Follow-ups 5 and 6 are in the README.

## Abstract

We study a p-bit-style stochastic binary network that plans in a windy gridworld while an agent moves through it, re-planning at every step from a warm start under a per-step deadline. The question is whether the network can decide by itself how much to compute, using only its own time averages, and whether doing so is cheap compared with standard planners on the same model. (1) A stopping rule that estimates the expected loss of the current action choice from the network's time averages and stops when that estimate stops moving (ELed, and a corrected version ELed2) needed 0.22–0.34× the p-bit updates of our earlier per-state rule after a passage was blocked. Its loss stayed within a pre-set absolute margin. This held in one pre-registered confirmatory test (12 unused maps per size, 16×16 and 24×24) and in two further sets of unused maps. It does not save updates when nothing changes, and the margin is lenient in relative terms. (2) Against standard planners on the same transition table (the agent's model) (value iteration, prioritized sweeping, RTDP, LRTDP), counted by arithmetic operations, the network used about 10³–10⁴ times more operations than the cheapest standard planner that reached the same or a smaller planning error. The pre-registered comparison could only be evaluated on the no-change course: 6.8×10³ (16×16) and 2.5×10⁴ (24×24) times the cheapest standard planner. The comparison mostly reflects the present implementation, in which every tick computes action values exactly and evaluates the stopping rule; the native p-bit part is only 30–40% of the operations. (3) Replacing those exact computations with counts of bit outcomes ("count-only" variants) kept the planning error only when the stopping decision alone was replaced. When action selection was also replaced, the planning error rose by one to two orders of magnitude, even after one round of corrections. (4) Under an assumed 45 nm energy table, the network would match the cheapest standard planner only if everything except the native p-bit operations were free and one native operation cost at most about 0.1–7 fJ. Counting the remaining arithmetic, it does not break even at any p-bit energy. These results are from one small family of gridworlds with a small tabular model, where exact planning is cheap. They mark where the present design does not pay off. They are not evidence about p-bit hardware in general.

## 1. Introduction

A p-bit (probabilistic bit) is a binary unit that switches at random with an input-dependent probability. Coupled p-bits can sample from Boltzmann-like distributions, and hardware proposals promise many such units in parallel at low energy (Camsari et al. 2017; Borders et al. 2019; Aadit et al. 2022). Our wider design idea is to use p-bits for the slow, model-based planning part of an agent, so that how long to plan is set by the planner's own state, not fixed from outside. This report covers the part of that line in which an agent plans while acting in a maze that changes partway (repository Follow-ups 5 to 7, experiments s16–s24).

We asked two questions, in this order:

- **Q1 (stopping).** Can a p-bit-style network decide when to stop computing from its own time averages (values, their noise, rollout occupancy), without per-state thresholds set from outside, and still act about as well as a rule with a hand-set accuracy?
- **Q2 (cost).** If so, does it need fewer operations than standard planners that use the same model? If not, what would a native p-bit operation have to cost for it to break even?

Before each experiment we wrote the plan and the decision lines, and only then looked at the results. Analyses added afterwards are marked as post hoc.

## 2. Related work

**Stopping and convergence tests.** Our first rules (Follow-ups 4 and 5) compared per-state value changes or the estimated remaining drift with a fraction of the value. This is close to residual-based stopping in value iteration and to labeling solved states in LRTDP (Bonet & Geffner 2003) and BRTDP (McMahan et al. 2005). Stopping a stochastic estimate when it stops moving relates to convergence detection in stochastic approximation (Pflug 1990; Chee & Toulis 2018) and to fixed-width stopping in MCMC (Jones et al. 2006; Flegal et al. 2008). Thinking about computation in terms of how much the current choice might lose follows rational metareasoning (Russell & Wefald 1991; Lieder & Griffiths 2017). We do not compute the value of computation itself. The expected-improvement formula is borrowed from Bayesian optimization (Jones et al. 1998).

**Standard planners.** Value iteration (Jacobi and Gauss–Seidel), prioritized sweeping (Moore & Atkeson 1993), RTDP (Barto et al. 1995), LRTDP (Bonet & Geffner 2003), sparse sampling (Kearns et al. 2002) and rollout algorithms (Bertsekas et al. 1997). All of them use the same table as our network.

**Planning and control with stochastic binary units.** Free-energy-based reinforcement learning with Boltzmann machines (Sallans & Hinton 2004), planning as probabilistic inference (Toussaint & Storkey 2006; Levine 2018), Ising machines for model-predictive path-integral control (arXiv:2512.15533), neuromorphic random walks for Markov chains (Severa et al. 2018; Smith et al. 2022), and p-bit annealers and their update costs (Aadit et al. 2022; Onizawa & Hanyu, arXiv:2604.01564). Computing with bit-stream counts is stochastic computing (Gaines 1969), which has also been applied to deep reinforcement learning hardware (Li et al. 2017, arXiv:1710.03792). In s24, double estimation follows van Hasselt (2010).

**What is different here.** Each component exists. In the literature we reviewed, we did not find a study that lets a p-bit-style network set its own per-step compute budget from its time averages while re-planning in a changing environment, and then compares the result in counted operations with standard planners on the same model. This is a limited literature observation, not a claim of priority. The main contribution is the measured outcome, including where it fails.

## 3. Setting and network

**Environment.** Windy-Gridworld-style mazes (16×16 and 24×24, 15% obstacles) with stochastic wind displacements at six levels, generated from seeds. A problem is a start and a goal whose first shortest path has length at least $n$. The world changes at a fixed step on a fixed cell two thirds along that path. Courses: a *blocked passage* (a 3×3 block of rock that becomes visible once it enters the agent's 5×5 view), *no change*, and, in some runs, a *weak change* that hardly alters the best actions. The only reward is 1 at the goal, with discount $\gamma=1-1/(2n)$ for an $n\times n$ map.

**The agent's model.** The agent starts from the true initial map, so the task is adaptation to change, not learning the map. Rocks are updated from the view. Wind is a per-cell belief over levels, updated from where the agent was carried with a change-point filter of the Bayes-Factor-Surprise form (Liakoni et al. 2021). Planning uses the resulting transition table $\hat P$.

**Network.** Each state $s$ holds $K=n$ binary replica units $w_k(s)$. At each tick the action at $s$ is drawn from a softmax over $Q_t(s,a)=\sum_j\hat P(j\mid s,a)\,m_t(j)$ at a per-state temperature set from the estimated uncertainty, and each replica unit is set to 1 with probability

$$\Pr[w_k(s)=1]=\gamma\sum_j \hat P\big(j\mid s,a_t(s)\big)\,w_k(j).$$

The time averages of the units, $m_t(s)$, act as value estimates. Their averaging length grows over time and is reset by a jump test or by a detected change. Rollouts on the model give state occupancies $o_s$. We call it a *p-bit-style stochastic binary network*. Its couplings are directed and gated by the action, so it has no guaranteed energy function, and we do not claim that it samples a Boltzmann distribution. The exact update equations are in the README (Follow-ups 3 and 5).

**Plan-while-acting protocol.** Before the first step the network warms up until the Follow-up 5 rule stops it. At every agent step it continues from its current state (warm start) for at most $8n$ synchronous ticks, then the agent takes the read-out action. **Loss** is the mean regret, against the true-world optimal $Q$, of the actions taken after the change. **Planning error** (s23–s24) is the loss minus the loss of exact value iteration on the agent's own table (vi_model). It separates planning quality from the error of the agent's model.

## 4. Q1: a stopping rule based on the network's own expected-loss estimate (s18–s23)

**Rule.** At every tick, ELed reads $Q_m(s,a)=\sum_j P(j\mid s,a)m_j$ and propagates a correction $\Delta$ from downstream along the read action. It forms corrected values $Q_2$ with an uncertainty proxy $V_Q$. For each state it computes the expected improvement of the best alternative over the chosen action, $\mathrm{EI}_s=g_s\Phi(g_s/\sigma_s)+\sigma_s\varphi(g_s/\sigma_s)$, and averages it with occupancy weights, $L_t=\sum_s w_s\mathrm{EI}_s$. It stops when $|L_t-L_{t-\tau_0}|\le \mathrm{sd}(\Delta L)\sqrt{\tau_0}$, with $\tau_0=20$ as in earlier follow-ups. There is no per-state threshold and no threshold on $L$ itself. The full equations and their approximations are in the README (Follow-up 6). ELed2 (s23) fixes two problems found by checking the code. $Q_2$ lacked the factor $\gamma$ that $V_Q$ carried, which biased the calibration. The variance of the gap also counted shared successor states twice; it now uses the diagonal approximation $\gamma^2\sum_j(P_{c}-P_{r})_j^2V_j$.

**Course of the work.** Allocating updates per state did not hold up on new maps: priority-based allocation (s18, stages 1–2) failed, and in the budget-free version (s19) the occupancy factor alone carried the gain. The expected-loss stopping rule was selected in an exploratory run (s20). The simplest form, without the propagated correction, failed at 16×16 (s21). ELed was then fixed as the main agent before a confirmatory run (s22).

**Results (blocked passage, relative to the Follow-up 5 rule S17 with $\delta=2.5\%$).** Pre-set line: one-sided 95% upper bound of the update ratio below 0.9, and of the loss difference at most 0.0005. Bounds come from a percentile bootstrap over maps.

| Experiment | Maps | Role | Updates 16×16 | Loss diff. upper bound 16×16 | Updates 24×24 | Loss diff. upper bound 24×24 |
|---|---|---|---|---|---|---|
| s20, ELed | 149–160 | exploratory | 0.33 | +0.00004 | 0.27 | +0.00007 |
| s21, ELed | 161–172 | comparison agent | 0.32 | +0.00010 | 0.24 | +0.00009 |
| s22, ELed | 173–184 | **pre-registered main** | 0.34 (ub 0.37) | +0.00008 | 0.27 (ub 0.29) | +0.00015 |
| s23, ELed2 | 173–184 (reused) | replication of the fix | 0.27 (ub 0.28) | +0.00019 | 0.22 (ub 0.25) | +0.00009 |

Ticks fell by the same ratio, because both rules update every state at every tick. On the newer unused maps 185–196 (s23 stage 3, post hoc), ELed2 used 0.51× (16×16) and 0.37× (24×24) the operations of S17 on the blocked passage.

**Limits of Q1.**

- The margin 0.0005 is larger than S17's own loss (0.00043 and 0.00015), so it is lenient in relative terms. In s22 at 24×24, a relative loss increase of up to about 2× is not ruled out (post hoc ratio analysis; upper bound 2.11).
- With no change, ELed did not save updates (0.89–1.16× S17). ELed2 brought this to 0.92× and 0.64×, but S17 with a looser $\delta=5\%$ used only 0.06–0.25×. On the no-change course ELed2 used 1.3× and 1.8× the operations of S17 (s23 stage 3).
- The noise estimate is too conservative. At stopping, the calibration statistic $z$ has standard deviation 0.07–0.4 against the ideal 1 (development maps). The AR(1) autocorrelation inflation accounts for only part of this.
- The s23 replication reused the s22 maps, so it is not a new confirmatory test of ELed2.
- Global constants ($\tau_0$, the deadline $8n$, the warm-up $\delta$) are still set from outside.

## 5. Q2: comparison with standard planners on the same model (s23 stage 3)

**Protocol (pre-registered, run at reduced scale).** Unused maps 185–196, 16×16 and 24×24, blocked passage and no change, one run each. Standard planners re-plan at every step on the agent's table, starting from the previous values. VI (Jacobi and Gauss–Seidel), prioritized sweeping and LRTDP used stopping parameters 0.05, 0.0125 and 0.003, and RTDP used 2, 8 and 32 trials per step. Costs are operation counts by category (multiplications, additions, comparisons, nonlinear functions, random draws, priority-queue steps; memory bytes reported separately), derived from the sizes the code touches. **W1** weights every operation as 1. **W2** weights nonlinear functions 20 and random draws 10. Stopping tests and the work needed when the table changes (re-seeding, predecessor lists, LRTDP unlabeling) are counted for every method. During the run we fixed two problems on the standard side and re-ran all standard planners. Prioritized sweeping had queued duplicate entries, so we rewrote it with one entry per state and lazy deletion. The table-change work had not been counted at first.

**Pre-registered result.** The accuracy target was mean regret after the change at most $\varepsilon_R=0.0005$ on at least 90% of maps. On the blocked passage no method reached it, not even vi_model, because the loss there was set by the error of the agent's model, not by planning. The pre-registered ratio could therefore be computed only for the no-change course. There, ELed2 used 6.8×10³ (one-sided 95% interval [6.1×10³, 7.7×10³]) times the W1 operations of the cheapest standard planner at 16×16, and 2.5×10⁴ ([2.1×10⁴, 2.9×10⁴]) at 24×24. Against RTDP alone the ratios were 1.5×10³ and 3.8×10³. W2 gave nearly the same picture.

**Post hoc view (planning error).** Table 2 and Fig. 1 compare each method's planning error with its cost. The cheapest standard planner with mean planning error no larger than ELed2's was prioritized sweeping in every condition.

| Condition | ELed2 planning error [95% CI] | ELed2 W1 | Cheapest standard planner (W1) | Ratio | Ratio, native p-bit part free |
|---|---|---|---|---|---|
| 16×16 blocked | +0.00020 [+0.00006, +0.00036] | 8.8×10⁸ | PS 0.0125 (4.9×10⁵) | 1.8×10³ | 1.3×10³ |
| 24×24 blocked | +0.00007 [−0.00004, +0.00019] | 4.5×10⁹ | PS 0.0125 (7.5×10⁵) | 6.1×10³ | 3.7×10³ |
| 16×16 no change | +0.00001 | 6.4×10⁸ | PS 0.05 (9.5×10⁴) | 6.8×10³ | 4.8×10³ |
| 24×24 no change | 0.00000 | 5.1×10⁹ | PS 0.003 (2.1×10⁵) | 2.5×10⁴ | 1.5×10⁴ |

![Fig. 1](fig1_error_vs_ops.png)

*Fig. 1. Planning error (loss minus the loss of exact value iteration on the agent's table) against W1 operations after the change, new maps 185–196, mean over 12 maps. Errors are printed to five decimals in the summaries; zero is drawn at 10⁻⁶.*

**Why.** In the present network every tick computes $Q_m$ exactly for all states and actions, evaluates the stopping rule, and maintains the averages. The native p-bit part, meaning the replica multiply-accumulates and the bit decisions, is only 30–40% of ELed2's operations. With no change, the standard planners do almost nothing, while the network keeps sampling every state.

## 6. Count-only variants (s24, development maps)

To remove the exact computations, we replaced parts of ELed2 with operations on counts of bit outcomes:

- **Ra:** each action gets its own $K$ replica bits, and the action with the most hits is chosen.
- **Ram:** Ra plus integer counters for the averages.
- **Rs:** stop when the decisions at visited states have not changed for $\tau_0$ ticks.
- **Rall:** all of these, plus a squared binomial-variance test for change detection.

After this failed, we tried one round of corrections, decided in advance to be the only one. **Rad** adds double estimation (separate bits choose the action and supply its value; van Hasselt 2010). **Rall2** is Rall plus double estimation, plus excluding states whose count gap is within binomial noise from the stopping decision, plus sampling all actions only at states whose decision is unstable. Pre-set line: the one-sided 95% upper bound of the planning error at most ELed2's error + 0.0005. Development maps 101–106 (reduced from 12 to 6 maps to save time, because the differences were large).

![Fig. 2](fig2_count_variants.png)

*Fig. 2. Planning error (left) and W1 operations relative to ELed2 (right) of the count-only variants, development maps 101–106, mean over 6 maps.*

- **Replacing only the stopping decision (Rs)** kept the planning error close to ELed2's (+0.00001 to +0.00038). However, 28–50% of steps ran to the deadline, and the cost was 1.0–2.0× ELed2.
- **Choosing actions by hit counts (Ra)** raised the planning error to about +0.0025 in every condition, more than ten times ELed2's, and the cost rose to 1.9–2.7×, because all actions are sampled.
- **All replacements (Rall)**: error +0.011 to +0.016, cost 9–19×, nearly every step to the deadline.
- **After the corrections (Rall2)**: error +0.0015 to +0.0077, which is 1/2 to 1/10 of Rall's. The cost fell to 0.4–0.7× ELed2, and no step ran to the deadline. It still failed the pre-set line, so the result is recorded as "worse". Double estimation looked effective on a single development map but not on six.
- **Interpretation (hypothesis, untested).** The original network selects actions from long time averages, so selection sharpens as the averages lengthen. Selecting from the hits of one tick keeps a selection noise that does not shrink over time. Accumulating per-action hit counts over time would be the next form to try.

The integer (16-bit) versions of VI and prioritized sweeping and the model-based rollout planner were implemented but not run, because the new-map stage of s24 was not started.

## 7. Break-even energy under an assumed model

We asked what energy $e_b$ per native p-bit operation (one multiply-accumulate step of a replica field, or one bit decision) would let ELed2 match the cheapest standard planner of Table 2 on the s23 new maps. Energies per operation are from Horowitz (ISSCC 2014, 45 nm): 32-bit float add 0.9 pJ, multiply 3.7 pJ, 32-bit integer add 0.1 pJ, multiply 3.1 pJ, and 8 KB SRAM access 10 pJ per 64 bits (5 pJ per 32 bits). We set the 16-bit integer values to half the 32-bit ones; this is our assumption. A nonlinear function counts as 20 float additions and a random draw as 10 integer additions. Three levels:

| Level | What is counted for ELed2 | Break-even $e_b$ |
|---|---|---|
| 1 | only the native p-bit operations, at $e_b$; everything else free | 0.3–6.6 fJ against float standard planners, 0.1–3.0 fJ against 16-bit integer ones (1/500 to 1/30,000 of a float multiply) |
| 2 | plus all other arithmetic, comparisons and random draws | none: the rest alone costs more than the whole standard planner |
| 3 | plus memory traffic | none |

This is a sensitivity calculation on an assumed model. We did not compare $e_b$ with measured energies of p-bit devices, and we make no claim about whether devices reach it. The table does show that the present design spends most of its operations outside the native p-bit part, so a cheaper p-bit alone would not close the gap.

## 8. Limitations and what is not shown

- One family of small gridworlds with a tabular model, two sizes, 12 maps per condition (6 on development maps in s24). Exact planning is cheap here, a setting that favors exact methods over sampling-based ones.
- Software simulation only. Operation counts are derived from the code's structure, not measured on hardware. Parallel width (all states update in one tick) was not credited in the cost.
- Pre-registered lines that were **not met**:
  - s18 stages 1–2 and the s19 comparison with uniform allocation.
  - The s21 main agent at 16×16.
  - The s22/s23 secondary lines on the no-change course.
  - B0/B1 of s23 on the blocked passage (not definable).
  - The s24 question on loss (worse, before and after the corrections).
- Several analyses are post hoc: the relative loss ratio in s22, the planning-error view of s23, and the s24 break-even table.
- The ELed implementation used in s20–s22 contains the $\gamma$ inconsistency described in the README. ELed2 fixes it but was confirmed only on reused maps.
- With 12 independent maps per size, the coverage of the bootstrap bounds is uncertain.

## 9. Outlook

On a small tabular maze, a p-bit-style planner competes with exact methods that are already cheap, and it loses by three to four orders of magnitude in operations in its present form. Two directions follow, neither tested here:

1. Remove the exact per-tick computations without losing selection accuracy, for example with time-accumulated per-action counts.
2. Move to problems where standard planners cannot enumerate the state space or must satisfy many constraints at once. Massively parallel sampling has a natural role there, and this kind of comparison could come out differently.

The stopping rule of Section 4 does not depend on the maze and could be carried to such problems.

## Reproduce

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # required: multi-threaded BLAS changes the numbers
cd results/followup7
cat s23_stage3_pre_*.txt s23_stage3_posthoc_*.txt   # Section 5 tables (summaries of s23_stage3_raw.tgz)
cat s24_fix_summary.txt s24_breakeven.txt           # Sections 6-7
cd ../../report && python make_figures_report.py    # figures; parses the summaries above (needs matplotlib)
```

Runs: `code/followup6/s19.py` (episodes and agents; `--agents ELed2,PSm_0.0125,...`), `code/followup7/planners23.py` (standard planners), `code/followup7/ops23.py` (operation counting), `code/followup7/s24.py` (count-only variants and the energy model), `code/followup7/analyze23_s3.py`, `analyze23_s3b.py` and `breakeven24.py` (summaries). The commands for Follow-up 6 are in the README.

## References

- Aadit, N. A. et al. (2022). Massively parallel probabilistic computing with sparse Ising machines. *Nature Electronics* 5, 460–468.
- Barto, A. G., Bradtke, S. J., & Singh, S. P. (1995). Learning to act using real-time dynamic programming. *Artificial Intelligence* 72, 81–138.
- Bonet, B., & Geffner, H. (2003). Labeled RTDP: Improving the convergence of real-time dynamic programming. *ICAPS*.
- Bertsekas, D. P., Tsitsiklis, J. N., & Wu, C. (1997). Rollout algorithms for combinatorial optimization. *Journal of Heuristics* 3, 245–262.
- Borders, W. A. et al. (2019). Integer factorization using stochastic magnetic tunnel junctions. *Nature* 573, 390–393.
- Camsari, K. Y., Faria, R., Sutton, B. M., & Datta, S. (2017). Stochastic p-bits for invertible logic. *Physical Review X* 7, 031014.
- Chee, J., & Toulis, P. (2018). Convergence diagnostics for stochastic gradient descent with constant learning rate. *AISTATS*. arXiv:1710.06382.
- Flegal, J. M., Haran, M., & Jones, G. L. (2008). Markov chain Monte Carlo: Can we trust the third significant figure? *Statistical Science* 23, 250–260.
- Gaines, B. R. (1969). Stochastic computing systems. *Advances in Information Systems Science* 2, 37–172.
- Horowitz, M. (2014). Computing's energy problem (and what we can do about it). *ISSCC*.
- Jones, D. R., Schonlau, M., & Welch, W. J. (1998). Efficient global optimization of expensive black-box functions. *Journal of Global Optimization* 13, 455–492.
- Jones, G. L., Haran, M., Caffo, B. S., & Neath, R. (2006). Fixed-width output analysis for Markov chain Monte Carlo. *JASA* 101, 1537–1547.
- Kearns, M., Mansour, Y., & Ng, A. Y. (2002). A sparse sampling algorithm for near-optimal planning in large Markov decision processes. *Machine Learning* 49, 193–208.
- Levine, S. (2018). Reinforcement learning and control as probabilistic inference. arXiv:1805.00909.
- Li, Z. et al. (2017). Towards hardware deep reinforcement learning with stochastic computing. arXiv:1710.03792.
- Liakoni, V., Modirshanechi, A., Gerstner, W., & Brea, J. (2021). Learning in volatile environments with the Bayes factor surprise. *Neural Computation* 33(2), 269–340.
- Lieder, F., & Griffiths, T. L. (2017). Strategy selection as rational metareasoning. *Psychological Review* 124, 762–794.
- McMahan, H. B., Likhachev, M., & Gordon, G. J. (2005). Bounded real-time dynamic programming. *ICML*.
- Moore, A. W., & Atkeson, C. G. (1993). Prioritized sweeping. *Machine Learning* 13, 103–130.
- Onizawa, N., & Hanyu, T. arXiv:2604.01564 (p-bit Ising machine update schemes and their cost).
- Pflug, G. Ch. (1990). Non-asymptotic confidence bounds for stochastic approximation algorithms with constant step size. *Monatshefte für Mathematik* 110, 297–314.
- Russell, S., & Wefald, E. (1991). Principles of metareasoning. *Artificial Intelligence* 49, 361–395.
- Sallans, B., & Hinton, G. E. (2004). Reinforcement learning with factored states and actions. *JMLR* 5, 1063–1088.
- Severa, W., Lehoucq, R., Parekh, O., & Aimone, J. B. (2018). Spiking neural algorithms for Markov process random walk. *IJCNN*. arXiv:1805.00509.
- Smith, J. D. et al. (2022). Neuromorphic scaling advantages for energy-efficient random walk computations. *Nature Electronics* 5, 102–112. arXiv:2107.13057.
- Toussaint, M., & Storkey, A. (2006). Probabilistic inference for solving discrete and continuous state Markov decision processes. *ICML*.
- van Hasselt, H. (2010). Double Q-learning. *NeurIPS*.
- Ising machines for model predictive path integral-based optimal control. arXiv:2512.15533.
