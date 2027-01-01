# A p-bit-style Boltzmann machine that learns transitions from local observations and plans zero-shot in larger unseen maps

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25604251.svg)](https://doi.org/10.5281/zenodo.25604251)

English | [日本語](README_ja.md)

![AKANE Architecture system diagram (concept). The part tested here is outlined in red.](figures/akane_architecture_en.png)

*AKANE Architecture system diagram (concept). The part tested here is outlined in red.*

**Summary:** a small, fully reproducible experiment (NumPy only, CPU). A p-bit-style conditional restricted Boltzmann machine (conditional RBM, Gibbs sampling simulated in software) learns a one-step transition model of a maze with inertia (the agent slides until it hits an obstacle) from random-action trajectories, with no hand-written transition rules and no absolute position. Planning propagates stochastic reachability indicators backward from the goal on the learned transition table: the iteration at which a state first becomes reachable, averaged over replicas, is used as its estimated distance to the goal (backward search / the wavefront method, carried out by sampling Bernoulli units). The model is trained on 8×8 maps and used without retraining on unseen 8×8, 16×16 and 32×32 maps.

**Background in brief.** A *p-bit* (probabilistic bit) is a device that keeps switching between 0 and 1 at random, with a probability set by its inputs; coupled p-bits sample from a Boltzmann distribution, visiting low-energy states with high probability. The AKANE Architecture (Adaptive Kinetic Attractor for Nonlinear Emergence, https://mst-design.jp/research/) is a design concept in which a small language model handles language input and output, while a p-bit network performs world-model learning, prediction and planning through physical stochastic dynamics. This experiment tests the smallest instance of that planning module ([Background](#background-p-bits-and-the-akane-architecture)). It is separate from the TADORI experiments in [akane-e2-experiments](https://github.com/mst-design2020/akane-e2-experiments).

**Key points.** The agent slides until it hits an obstacle; the action is the push direction (5 actions). The model sees only the 3×3 obstacle neighbourhood around the agent, its velocity and the action, and learns the next state. On maps up to 16 times the area of the training maps (20 maps per size), it reached the goal in every test problem; so did MLPs with about the same number of parameters trained on exactly the same data. **The result is comparable performance; we do not claim the p-bit model is better.**

**For researchers:** the model, the learning rule, the planner and their exact formulas are in [Computational details](#computational-details), with a script that checks the code against the formulas. The decision criterion was written before the main runs ([Interpreting the results](#interpreting-the-results)).

**Main findings** (one small 2D toy environment; software simulation only; see [What is and is not shown](#what-is-and-is-not-shown)):

- **A chain of small conditional RBMs learns the local rule; a single one does not.** A single conditional RBM predicting all four output variables at once reached about 88–91% one-step accuracy, failing mostly on y, which depends on whether the agent could move in x. Predicting one variable at a time, with earlier predictions clamped, raised this to 99.9–100%.
- **The learned rule transfers to larger maps without retraining.** Trained on 8×8 maps, the chain plus backward reachability sampling reached the goal in all 2,000 + 2,000 + 1,000 problems on unseen 8×8, 16×16 and 32×32 maps (20 maps per size), on essentially shortest paths.
- **MLPs do as well.** An MLP chain with about the same number of parameters (7,308 vs 7,602) and an MLP over all 81 joint outcomes also solved every problem. Only a single MLP with independent outputs dropped a few (997/1,000 at 32×32). By the criterion fixed before the runs, the p-bit chain is **comparable**.
- **This task does not show a need for sampling.** Exact training (K=0) and training with real Gibbs sampling (K=100) give the same results, because each output variable has only 3 values. Settings where sampling might matter (stochastic transitions, too many outcomes to enumerate) were tried in Follow-up 1, where the p-bit model underperformed MLPs.
- **Follow-up 3 (2026-12-08):** in a Windy-Gridworld-style environment with up to about 250 successor states per step, a network of p-bit-inspired stochastic binary units also performs action selection, sets a per-state temperature from its own estimated uncertainty (adaptive annealing), and stops by itself under a stopping rule. Its success rates were broadly comparable to value iteration on the same learned transition table: all 9 held-out map-size combinations were within ±3 percentage points; in the development maps 8 of 9 were no more than 3 points below (one was 3.3 below, and two were more than 3 above, which we do not read as better). The pre-set main criterion was not met, because in some 16×16 maps the network stopped by itself in fewer than 90% of problems. The median number of synchronous update steps before stopping did not grow from 16×16 to 32×32, but the work per step grows with the map. Everything is simulated on a CPU, where it is slower than value iteration; no speed or energy advantage is shown ([Follow-up 3](#follow-up-3-action-selection-inside-the-p-bit-network-with-per-state-adaptive-annealing-and-a-self-stopping-rule-2026-12-07-to-12-08)).
- **Follow-up 4 (2026-12-09):** we compared the Follow-up 3 stopping rule with fixed step budgets and standard convergence tests (value change, split R-hat, patience, a collapsing bound) on the same network and the same trajectories, with success computed exactly. The pre-set criteria for the Follow-up 3 rule were not met: about one fifth of problems never stopped, for causes we identified. A per-state version of a windowed value-change test (each state compares its own change with its own value; one shared "any state still changing" signal) stopped in 99–100% of problems on held-out maps, lost about 0.3 percentage points of success on average and needed no retuning across sizes, while a fixed budget tuned on 16×16 stopped too early in 42% of held-out 32×32 problems. It is about equal to the usual windowed test, not better. A rule that stops at a requested accuracy $\delta$ met $\delta=0.05$ in 96–100% of stopped problems but often hit the step cap; $\delta=0.1$ was too loose at 32×32 ([Follow-up 4](#follow-up-4-when-should-the-network-stop-its-own-stopping-rule-compared-with-fixed-budgets-and-standard-convergence-tests-2026-12-09)).
- **Follow-up 5 (2026-12-09 to 12-11):** the network kept running while an agent moved through 16×16 wind mazes that change partway, warm-started at every step with a per-step deadline. Most remaining errors were at states the Follow-up 4 test had already declared settled, while their long running averages were still drifting. A per-state rule that stops when the estimated remaining drift plus noise is at most $\delta=5\%$ of the value (with $\delta$ fixed before these experiments) cut that error to about 1/3 at about 2–2.8 times the updates. Against a tighter $\varepsilon=0.1$ it used fewer updates with slightly more error, its warm-up stopped by itself in every problem at 24×24 and 32×32 (17 of 18 at 16×16), and on error–cost curves was better than $\varepsilon$ at 24×24 and equal at 16×16. Several pre-set criteria were not met; no standard planner was compared ([Follow-up 5](#follow-up-5-planning-while-acting-in-a-maze-that-changes-and-a-stopping-rule-based-on-the-estimated-remaining-drift-2026-12-09-to-12-11)).
- **Follow-up 6 (2026-12-17 to 12-19):** in the same plan-while-acting setting, we tried to let the network decide how much to compute, and where, from its own time averages. Allocating updates per state (s18, s19) did not hold up on new maps. A stopping rule (ELed) that computes a proxy for the regret of the current action choice from the network's time averages (values, their noise, rollout occupancy) and stops when that proxy stabilizes uses no per-state threshold. Selected in an exploratory experiment and then fixed as the pre-registered primary method before a run on 12 held-out maps per size, it needed 0.34× (16×16) and 0.27× (24×24) the p-bit updates and ticks of the Follow-up 5 rule after a passage was blocked, within a pre-set absolute regret margin (met at both sizes; the margin is lenient in relative terms, and at 24×24 a relative increase in regret of up to about 2× is not ruled out). It does not save updates when nothing changes, and the simplest form with parts removed failed at 16×16 ([Follow-up 6](#follow-up-6-stopping-computation-when-a-regret-proxy-computed-from-the-networks-own-time-averages-stabilizes-2026-12-17-to-12-19)).
- **Follow-up 7 (2026-12-24) and technical report:** a corrected rule (ELed2) was compared in counted operations with value iteration, prioritized sweeping, RTDP and LRTDP on the same model. On held-out maps the network needed 1.8×10³ to 2.5×10⁴ times more counted operations than the lowest-cost standard-planner setting with no larger planning error (post hoc; the pre-registered ratios, available only without a change, were 6.8×10³ and 2.5×10⁴). Native p-bit operations are only 29–38% of the network's counted operations; replacing the remaining exact computations with counts of unit states kept the planning error only for the stopping rule. In its present form the design does not pay off in this setting. All of Follow-ups 5–7 are summarized in an English technical report: [report/report.pdf](report/report.pdf) (Zenodo, DOI [10.5281/zenodo.25604251](https://doi.org/10.5281/zenodo.25604251)) ([Follow-up 7](#follow-up-7-operation-count-comparison-with-standard-planners-and-count-based-variants-2026-12-24)).
- **Separate line (2026-12-25): the Gibbs distribution of a congestion game.** We moved to a problem whose standard method is itself Gibbs sampling: logit route choice in a finite-population congestion game. A random-scan independent-set block Gibbs sampler kept the target distribution, and its idealized parallel-update ESS ratio over single-traveler updates was 18.8–23.8 on a 3,000-traveler synthetic demand on the Chicago Sketch topology (CPU simulation; no hardware speed or energy claim). Learning capacities from the full link-count likelihood beat mean-based fitting in only 11–15 of 24 conditions (pre-specified threshold 16), and a decision-screening experiment did not meet its threshold. Technical report: [report/crowd/report.pdf](report/crowd/report.pdf) (Zenodo, DOI [10.5281/zenodo.25618758](https://doi.org/10.5281/zenodo.25618758)) ([section](#separate-line-sampling-and-learning-with-the-gibbs-distribution-of-a-congestion-game-2026-12-25)).
- **Separate line (2026-12-25 to 12-26): Thompson sampling with Ising-type posteriors.** Daily route choice on a grid road network whose congestion follows a ferromagnetic Ising prior; only the chosen route is observed, so the posterior is again an Ising model and Thompson sampling needs one posterior sample per day. Modelling correlation helped on 16×16 grids (0.45–0.70 times the regret of independent baselines) but the pre-specified criterion was met in only 2 of 4 conditions. Exact sampling by monotone CFTP did not pay off per counted operation; a warm-started Gibbs chain with 16 sweeps per day had lower regret than Swendsen–Wang within the same operation budget on new instances (one condition), and one sweep per day was not enough (CPU simulation; no hardware claim). Technical report [report/ts/report.pdf](report/ts/report.pdf) ([section](#separate-line-thompson-sampling-with-ising-type-posteriors-on-a-road-network-2026-12-25-to-12-26)).
- **Separate line (2026-12-30 to 12-31): energy of sMTJ p-bit hardware for particle filtering.** On a 4×4 Ising field under Glauber dynamics, observed at four sites, a bootstrap particle filter with 128 particles had a normalized error within 10% of the exact-to-prior gap, while two lower-cost approximate filters (mean-field and 2×2 block) did not (preregistered, [osf.io/87w5x](https://osf.io/87w5x)). A hybrid filter whose propagation runs on thermal stochastic-MTJ p-bit cells met the same accuracy rule but, in a cost model with frozen parameter ranges, had a modelled median energy 22 times (5–95% over parameter draws: 4.8–116) that of the cheaper of two digital particle filters modelled on a 7 nm ASIC (preregistered, [osf.io/3ymfd](https://osf.io/3ymfd)). No hardware was built. A follow-up estimate (P5 stage 0, not registered) found that a voltage-tilted sMTJ read only at the sampling instant can make the probability-generating step cheaper than a random-number generator plus comparator if the device is fast, but that step is a few percent or less of an all-digital update. For sparse p-bit updates with 4 or 8 couplings (stage 0′, not registered), the whole-update gain over an all-digital p-bit with weights in registers was 1.35–1.5 times and over the same analog sum with an ordinary random-number generator 1.25–1.44 times, short of the pre-set factor of two; in learning the sMTJ design used more energy. In these modelled estimates, no energy gain of a factor of two or more was found. Technical report [report/phys/report.pdf](report/phys/report.pdf) ([section](#separate-line-energy-of-stochastic-mtj-p-bit-hardware-for-particle-filtering-2026-12-30-to-12-31)).

**Try it in 5 minutes** (CPU only, NumPy only):

```bash
git clone https://github.com/mst-design2020/pbit-local-world-model.git && cd pbit-local-world-model
pip install numpy
python summarize_fair.py                                   # the main table from the saved results (seconds)
cd code && python check_formulas.py                        # checks the code against the formulas below (about 30 seconds)
OMP_NUM_THREADS=1 python fair_run.py 1 8 ../outf           # reruns map seed 1, 8x8, every method (a few minutes)
```

Tested with Python 3.13 and NumPy 2.5. Colab notebooks with the same code are in `colab/`.

## How the study developed (why each question followed the last)

This study moved from one question to the next based on the results. Details are in the sections below.

1. **First maze (2026-12-03):** can a chain of four p-bit-style conditional RBMs (predicting one variable at a time) learn motion from local observations and plan on larger unseen maps? Yes, but on a par with an MLP trained on the same data. A single conditional RBM predicting all four variables at once did worse than the chain.
2. **Follow-up 1 (12-07):** stochastic transitions and several objects, as suggested by an external reviewer. One Boltzmann machine answered queries with different clamps. In the stochastic settings its error was lower than a single masked-input MLP used as a product of marginals, but higher than per-query MLPs and an MLP predicting one variable at a time; in forward accuracy on the deterministic maze it was also below the single MLP. Changes to training did not close the gap.
3. **Follow-ups 2–7 (12-07 to 12-24):** learning was left to an MLP and the p-bit network was used for planning (follow-up 2). Success rates matched value iteration, with no p-bit-specific advantage, so action selection was moved into the network as well, and the work centred on letting the network decide by itself how much to compute (follow-ups 3–6). Stopping rules meeting some of the pre-set criteria were obtained, but in small tabular mazes the design needed 3–4 orders of magnitude more operations than standard planners (follow-up 7).
4. **Separate lines (12-25 to 12-30):** where exact planning is cheap, counting operations cannot favour the network, so we moved to problems whose standard method is itself Gibbs sampling (a congestion game, Thompson sampling, a changing grid). Some conditions helped (for example, Thompson sampling with the exact correlated posterior had 0.45–0.70 times the regret of independent baselines on 16×16 grids), but only some of the pre-set criteria were met.
5. **Physics line (12-30 to 2027-01-01):** counting operations in software does not measure the strength of a p-bit as a physical device, so we estimated the energy of stochastic-MTJ hardware against digital methods at matched accuracy. For particle filtering on a 4×4 Ising field the hybrid needed a median of about 22 times the energy of the cheaper of two digital filters; for sparse p-bit updates the gain was 1.25–1.5 times. No gain of a factor of two or more was found in the cases studied.
6. **P2 stage 0 (01-01):** the particle filter of the physics line tracks a world that changes over time. As the first question that does not depend on energy, on the same 4×4 Ising field, we measured with exact filters how much a filter could gain by adapting its assumed transition rate when the world's rate changes. The potential gain was small, so no method was built.
7. **Next:** the second such question returns to the one marked on the architecture figure, whether this part can be learned. The chain of the first maze learned as well as an MLP; the single Boltzmann machine of follow-up 1 lost to per-query MLPs. The two differ in structure and in training, and which difference causes the drop is still unknown. We will change the working chain one step at a time towards the follow-up 1 model to find out. This is also a prerequisite for P3 of the physics roadmap (learning the world's rules while running), which was postponed; that roadmap said the learning barrier would be tested in P3. The self-stopping rules (follow-ups 3–7) and the congestion-game and Thompson-sampling lines ask different questions and are kept out of this experiment. The plan is in `plans/star/`; nothing has been computed yet.

## Background: p-bits and the AKANE Architecture

**p-bits.** A p-bit $s_i \in \lbrace 0, 1 \rbrace$ is a bit that is 1 with a probability set by its input:

$$
P(s_i = 1) = \sigma(I_i), \qquad I_i = \sum_j J_{ij} s_j + b_i, \qquad \sigma(z) = \frac{1}{1 + e^{-z}} .
$$

If connected p-bits keep updating one after another this way, the network visits each state $s$ with probability $p(s) \propto e^{-E(s)}$, where $E(s) = -\sum_{i<j} J_{ij} s_i s_j - \sum_i b_i s_i$. This is Gibbs sampling of a Boltzmann machine, done by physics instead of by a program. Proposed and built p-bits use, for example, stochastic magnetic tunnel junctions (Camsari et al., Phys. Rev. X 2017; Borders et al., Nature 2019). A p-bit is 0 or 1 at any moment, but its time average lies in $[0,1]$ and estimates a marginal probability. In this repository the p-bits are simulated in software.

**The AKANE Architecture (a concept, not an implemented system).**

![AKANE Architecture system diagram (concept). The part tested here is outlined in red.](figures/akane_architecture_en.png)

- **Language model.** A small LLM receives the input and produces the output in language. Simple questions are answered directly.
- **p-bit network.** The same network is meant to serve four uses, changing only which units are clamped: *learning* (from the difference between clamped and free statistics), *prediction* (clamp the current state and sample the rest), *planning* (clamp the goal) and *uncertainty estimation* (time averages; if uncertainty stays high, the request is returned to the language model).
- **GPU.** It encodes images and text into binary inputs for the network and decodes the network's outputs into a form the language model can use.
- The idea of a fast reactive mode plus a slower mode that plans with a world model follows LeCun's 2022 proposal ("A Path Towards Autonomous Machine Intelligence"); what is new in the concept is doing the slow mode with p-bits.

**Where this experiment sits.** Only the planning module, only learning, prediction and planning, in a small 2D toy environment, in software. The transition model is a p-bit-style Boltzmann machine trained with contrastive (clamped minus free) statistics; prediction is a Gibbs time average; planning clamps the goal and propagates reachability backward through a second set of binary units (one per state). The question in the sketch, "can this part learn?", is answered only for this toy environment. The encoder, the language model and p-bit hardware are not part of this experiment.

## Terms used here

| Term | Meaning in this repository |
|---|---|
| p-bit | A probabilistic bit that switches between 0 and 1 at random, with a probability set by its input. Here it is only simulated in software (Gibbs sampling of a Boltzmann machine); no hardware was used |
| Conditional RBM | A restricted Boltzmann machine whose energy also depends on fixed (clamped) input units $c$ |
| Chain of conditional RBMs | Four small conditional RBMs that predict the four output variables one after another, each with the earlier predictions clamped (the classifier-chain form) |
| K=0, K=100 | How the free (negative) phase expectation is computed: exactly (K=0) or from 100 Gibbs sweeps (K=100) |
| Transition table | The learned model's transition probabilities for every (state, action) of a map, used by the planner |
| Backward reachability sampling | Planning by propagating Bernoulli reachability indicators backward from the goal; a state's distance estimate is the iteration at which it first becomes reachable, averaged over 32 replicas |
| With / without online correction | Whether the transition table entry is overwritten and the plan recomputed when an observed transition differs from the prediction (Dyna-style) |
| MLP | Multilayer perceptron (ReLU, Adam), the baseline |
| Comparable | The difference did not meet the threshold fixed before the runs; not a claim of superiority |

## Method

**Environment.** A grid map with outer walls and obstacles. Each time step the agent moves at most one cell in x and then at most one cell in y. It keeps its velocity (−1, 0 or +1 per axis), so over several steps it slides until it hits an obstacle, and an action changes the velocity by one. Maps are generated at random from a seed. Because the agent moves at most one cell per axis per step, it always stays inside the 3×3 neighbourhood, so the 3×3 observation, the velocity and the action fully determine the next state (the environment is deterministic).

![A test map and the model's input](figures/room_view_en.png)

**Transition model: local and action-conditioned.**
- Input: the 3×3 obstacle neighbourhood around the agent, its velocity and the action. The absolute position is *not* given, so the same learned model can be used on any map.
- Output: four three-valued variables (dx, dy, next vx, next vy), relative to the agent.
- Model: a chain of four small conditional Boltzmann machines (conditional RBMs, 64 hidden units each). Each predicts one variable, with the earlier predictions clamped as extra input.
- **The prediction order is not fixed by hand.** 20% of the training data is held out, and the order is chosen greedily: at each step, the variable that the next model predicts best on the held-out data comes next. In every run dx came first (in the p-bit chain followed by vx), which matches the environment moving the agent in x first. This is an order chosen by held-out accuracy, and it differs between model types; it is not a discovery of causal structure.
- Training: contrastive ("clamped minus free") statistics with Adam. The free-phase statistics are time-averaged rather than taken from a single binary sample. Two versions:
  - K=0: the hidden units are summed out analytically and the 3 possible outcomes are listed, so the free-phase expectation is computed exactly (no sampling error during training);
  - K=100: an average over 100 Gibbs sweeps (close to CD-100). The output units are sampled; for the hidden units, the average is taken over their firing probabilities (sigmoid) given each sample, not over their 0/1 states.
  - With either training, prediction (building the table) runs 200 Gibbs sweeps and averages, over the sweeps, the probability of each output value given the current hidden state (first 20 sweeps dropped).

![The chain of four small conditional RBMs](figures/chain_en.png)

**Planning: backward reachability sampling.** The learned model is queried for every (state, action) of the map, and its predictions form a transition table. To do this the planner is given the 3×3 observation at every cell, that is, the map's obstacle layout. The model does not learn or store a map, but the planner uses one. Starting from the goal, a state's reachability indicator is set to 1 with a Bernoulli probability equal to the predicted probability of moving into a currently reachable state. The iteration at which a state first becomes reachable, averaged over 32 independent replicas, serves as its distance estimate. The agent takes the action whose expected distance estimate is smallest.

![Backward reachability sampling from the goal and the path taken](figures/wet_path_en.png)
- With online correction: if the observed transition differs from the prediction, it overwrites the table entry and the plan is recomputed.
- Without online correction: no such update.

**Baselines** (same inputs, same data, same planner):
- *MLP chain*: the same chain built from MLPs (64 hidden ReLU units each), with the prediction order chosen the same way;
- *MLP-81*: one MLP (128 hidden) choosing among all 4×3 = 81 joint outcomes at once;
- *MLP*: one MLP (128 hidden) with four independent 3-way outputs;
- *BFS*: breadth-first shortest-path search on the p-bit chain's table instead of backward reachability sampling.

**Data.** 4 training maps of 8×8, 20,000 random-action steps each. Test: map seeds 1–20 for every size, with 100 start–goal pairs per map for 8×8 and 16×16, and 50 for 32×32. Problems on the same map are correlated, so per-map figures are also given.

## Results

Maps never seen in training, no retraining, totals over map seeds 1–20, with online correction (`python summarize_fair.py` prints these from `results/fair`):

| method | 8×8 | 16×16 | 32×32 | one-step accuracy | parameters |
|---|---|---|---|---|---|
| p-bit chain (K=0) | 2000/2000 | 2000/2000 | 1000/1000 | 99.92–100% | 7,602 |
| MLP chain | 2000/2000 | 2000/2000 | 1000/1000 | 99.54–100% | 7,308 |
| MLP-81 | 2000/2000 | 2000/2000 | 1000/1000 | 100% | 13,137 |
| MLP | 2000/2000 | 1998/2000 | 997/1000 | 98.10–99.96% | 4,236 |
| BFS on the p-bit table | 2000/2000 | 2000/2000 | 1000/1000 | – | – |

- **One-step accuracy**: share of all (state, action) pairs of a test map where the most likely joint prediction gets all four variables right; range over maps.
- **Per map**: only the MLP falls below 100% on any map (lowest 99% at 16×16, 98% at 32×32); every other method is at 100% on every map.
- **Path length**: successful paths are essentially shortest for every method (steps ÷ true shortest = 1.000; MLP 1.006–1.027). Backward reachability sampling and BFS do not differ.
- **Without online correction**: only the MLP drops (8×8 99.60%, 16×16 98.35%, 32×32 97.30%); all others stay at 100%.
- **Prediction order**: in all 20 runs the p-bit chain put dx then vx first and the y variables after (the order of the two y variables varies). The MLP chain chose dx, dy, vx, vy in all 20 runs. The order depends on the model type.
- **Time** (one CPU core, per map): training takes about 88 s for the p-bit chain (it also trains the candidate models used to choose the order), 23 s for the MLP chain, 10 s for MLP-81 and 6 s for the MLP. Building the p-bit table takes 16 s (8×8), 93 s (16×16) and about 500 s (32×32) because of the 200 Gibbs sweeps. Parameter counts are matched; compute is not.
- **K=100.** Training with 100 real Gibbs sweeps (`results/chain3`, map seeds 1–5) also solved every problem at every size.
- **Planner ceiling.** With the true transition table, the planner solves all problems. Every failure of earlier versions came from prediction errors, not from the planner.

**Development history, including what did not work** (map seeds 1–5; all in `results/` and `plans/PLAN_S3.md`, Japanese):

| step | success with online correction, 8×8 / 16×16 / 32×32 |
|---|---|
| one conditional RBM for all four variables | 93.0 / 91.6 / 86.8% (MLP 99.0 / 98.0 / 96.0%) |
| chain, K=20, 1 training map | 98.4 / 94.6 / 92.8% |
| chain, K=0, 4 training maps × 20k steps | 100 / 100 / 100% |
| chain, K=100, same data | 100 / 100 / 100% |

The errors of the single model were almost all in the y variables (11–12% wrong, vs 0.2–0.8% in x). In this environment y depends on whether the agent could move in x, so y is conditional on x. Several other changes did not help and are recorded in the plan:
- online retraining;
- weight decay;
- larger networks;
- more training maps for the single model.

## Interpreting the results

- **Criterion fixed before the runs** (`plans/PLAN_S3.md`): if the p-bit chain is within 1 point of the MLP chain and MLP-81 on the per-map mean, the result is called **comparable**, never better. The result is comparable.
- Same data for every method: all models in a run are trained on exactly the same data.

## What is and is not shown

**Shown** (under the criterion fixed before the runs)
- A chain of small conditional RBMs, trained with contrastive statistics, learns the local transition rule of this environment from random-action data (99.9–100% of single steps), where a single conditional RBM does not (about 88–91%).
- The learned rule plus backward reachability sampling solves every test problem on unseen maps of 8×8, 16×16 and 32×32 (20 maps per size), without retraining.
- MLPs with about the same number of parameters, trained on the same data, do the same: comparable.

**Not shown**
- That the p-bit model is better than an MLP, or that sampling is needed for this task.
- Anything about speed or energy: no p-bit hardware was used.
- That the method works in environments with stochastic transitions, many objects, or raw observations.
- That the planner scales: it enumerates every state of the map.

**Limitations**

- A small 2D toy environment, deterministic and easy: the strong methods all sit at 99–100%. The 3×3 obstacle neighbourhood is given as input; a real system would need an encoder that learns such features from raw observations.
- **Transfer to larger maps follows largely from the design.** The input is local and has no position, so the same rule applies at any map size; a CNN or a lookup table over the same inputs would transfer in the same way. What the experiment shows is that this rule can be learned well enough by a p-bit-style Boltzmann machine. The single conditional RBM could not learn it (about 88–91% per step), but the chain could.
- **This task does not need p-bits.** Each output variable has only 3 values, so the exact computation (K=0) and sampling (K=100) give the same results. Sampling could only matter where transitions are stochastic or outcomes too many to enumerate. We tried this in Follow-up 1 below (the p-bit model underperformed MLPs).
- The planner uses the map's obstacle layout (see above) and enumerates every state of the map. This does not scale to large real-world state spaces. Planning on learned codes, without a full table, is future work.
- **No real p-bit hardware was used.** Everything is a software simulation, so nothing is claimed about speed or energy.
- Training data are random actions on small maps. Twenty map seeds per size; problems on the same map are correlated.

## Follow-up 1: with stochastic transitions and joint distributions of several objects, the p-bit model underperformed MLPs (2026-12-07)

The external review suggested two next steps: stochastic transitions, and several objects whose motions are correlated. We tried both in the same maze. **Under the criteria fixed before the runs, the p-bit model underperformed MLPs.** All pre-set criteria and every setting tried on the development map are in `plans/PLAN_S4.md` and `plans/PLAN_S5_tama.md` (Japanese).

**What was done**
- The model changed. The 3×3 observation is clamped. All other variables (current velocity, action, displacement, next velocity) are modelled jointly by one Boltzmann machine, with hidden units and lateral couplings between visible variables. At each training step a random subset of variables is clamped (the multi-prediction training idea of Goodfellow et al. 2013), so the same model can answer forward queries (next state) and backward queries (previous velocity).
- Stage 1: the deterministic maze. Stage 2: actions fail (slip) with probability 0.25. Stage 3: three objects receive the same action, and an unobserved shared latent variable (slipperiness) makes them slip together. In stage 3 the true distributions are computed exactly from the environment's rules.
- Baselines: one MLP per query type, and one masked MLP that receives a mask of the clamped variables (trained with the same random masks). In stage 3 the masked MLP is also used autoregressively, one variable at a time, as in order-agnostic NADE (Uria et al. 2014).

**Results** (maps 1–3; error = total variation distance from the true distribution, lower is better)

| Setting | p-bit Boltzmann machine | masked MLP | other MLP |
|---|---|---|---|
| Stage 1, forward accuracy | 84–90% | 97% | per-query 100% |
| Stage 1, backward (previous velocity) accuracy | 85–91% | 85–95% | per-query 93–94% |
| Stage 2, forward error (with replica exchange) | 0.13–0.14 | 0.21–0.23 | per-query 0.03 |
| Stage 3, no other object clamped | 0.33–0.37 | 0.61–0.62 (product of marginals) | one variable at a time 0.26–0.27 |
| Stage 3, one object clamped | 0.25 | 0.41 | 0.19–0.20 |
| Stage 3, two objects clamped | 0.13–0.14 | 0.22–0.23 | 0.10–0.12 |

(Stage 3 p-bit numbers use 1000 Gibbs sweeps; with 200 sweeps they were 0.39–0.43 / 0.27–0.29 / 0.14–0.16.)

**What we learned**
- One p-bit-style Boltzmann machine answered forward, backward and partially clamped queries. It also captured the correlation between objects, so its error was lower than the masked MLP used as a product of per-variable marginals.
- In accuracy it was worse than both the per-query MLPs and the masked MLP used one variable at a time.
- At inference time, the sampler got stuck in wrong modes. Two changes fixed this. The first initialises every free variable at the uniform distribution and refines the probabilities by mean-field iterations before sampling. The second runs several chains at different temperatures and swaps them (replica exchange). Both were added after seeing the first results.
- The remaining gap is in the learned model. On the development map, it did not shrink with any change to training: more sampling steps, initialising the training chains at the uniform distribution, other learning rates, pseudo-likelihood (Besag 1975), or twice the data. With twice the data, only the p-bit model got worse.
- Nothing is claimed about speed or energy; no p-bit hardware was used.

Code `code/followup/`, results `results/followup/`, logs `logs/followup/`, Colab `colab/s4_s5_colab.ipynb`.

## Follow-up 2: an MLP learns the transitions, p-bits only plan (backward sampling from the goal) (2026-12-07)

In Follow-up 1, the p-bit model underperformed MLPs when it had to learn the transitions itself. So the roles were split. **An MLP learns the transition probabilities. The p-bits do not learn; they use the MLP's predicted probabilities as they are and only plan, by propagating reachability probabilities backward from the goal.** This is the AKANE split of "learning on the GPU, inference on p-bits", tried in a small separate setup; it does not test the whole architecture. Pre-set criteria and development settings are in `plans/PLAN_A.md` and `plans/PLAN_S7_tama2.md` (Japanese).

**What was done**
- Environment: the 8×8 maze where an action fails (slips) with probability 0.25 (stage 2 of Follow-up 1). Step limit H = L + δ, where L is the shortest path length without slipping and δ is the slack (main: 1; secondary: 3). Not reaching the goal cell within H steps counts as failure.
- Planner (backward reachability sampling): one binary unit per state (position × velocity). The goal units are clamped to 1. At each iteration all units are updated synchronously; each unit becomes 1 with probability equal to the summed MLP-predicted probability of moving to a state that is currently 1 (reachable). After k iterations, the fraction of 1s estimates the probability of reaching the goal within k steps. Independent replicas run in parallel (N = 32; 128 in Result 2). The couplings are directed (next state → current state), so this is not a Boltzmann machine with symmetric couplings. The p-bits are simulated in software; no hardware was used.
- Baselines (all use the same MLP predictions, except the third, which uses the true transitions):
  1. MLP + CEM: action sequences of 10 steps, 200 candidates × 6 iterations, replanned every step. This is open-loop planning.
  2. MLP + value iteration: V_k(s) = max_a Σ_s' P(s'|s,a) V_{k-1}(s') with goal states at 1, computed exactly and used as a closed-loop policy.
  3. True transitions + value iteration: a reference upper bound.

**Result 1: planning success** (8×8 maps 1–5, 50 problems × 20 slip sequences each. All methods see the same problems and the same environment random numbers; planner random numbers are separate. Ranges are min–max over the five maps.)

| Step limit | p-bit | MLP + CEM | MLP + value iteration | true transitions + value iteration |
|---|---|---|---|---|
| H = L+1 | 0.63–0.76 | 0.41–0.52 | 0.62–0.78 | 0.64–0.77 |
| H = L+3 | 0.85–0.92 | 0.76–0.81 | 0.86–0.93 | 0.89–0.94 |

- Under the pre-set criteria, p-bit planning is "better" than CEM (20–25 points on all five maps) and "comparable" to value iteration (within 3 points on all five maps; a pre-set tolerance, not a statistical equivalence test). On 16×16 maps (no retraining), one of four comparisons (2 maps × 2 step limits) with value iteration differed by 3.9 points. Per-map numbers are in `results/followup2/`.
- The gap to CEM is the gap between a closed-loop policy (p-bits, value iteration) and open-loop planning (CEM); with slipping, closed-loop is expected to win. Fair baselines would be closed-loop sampling planners on the same model (RTDP, MCTS, ...), which were not run. Value iteration on the same predictions reaches the same success rate, **so these results show no advantage specific to p-bits.**

**Result 2: estimating the reaching probability (replica average)** (a fix added after seeing Result 1)
- The first version was over-optimistic: it estimated 0.82–0.90, while the actual rate was 0.63–0.76. Each replica picked its best action after seeing its own sampled outcomes, and a unit that became 1 stayed 1. This is hindsight optimism, the same form as in determinization in hindsight (Yoon et al. 2008) and the maximization bias of Q-learning (van Hasselt 2010).
- Fix: each state's action is chosen from the replica average, and all replicas use it. The binary states are resampled at every iteration. The same replicas are used both to choose actions and to estimate, so a small optimistic bias can remain. Replicas were increased from 32 to 128.
- Check: the estimate was compared with the success rate of actual runs that use separate random numbers (20 per problem). The criteria for the fixed version were set after choosing the number of replicas on map 0 and before running maps 1–5: mean estimate within 0.05 of the actual rate on every map, per-problem error no more than 0.02 worse than value iteration, and success within 3 points of value iteration.
- Result (maps 1–5): the mean estimate differed from the actual rate by 0.006–0.041; per-problem error was 0.076–0.116 (value iteration 0.077–0.110). Success rates did not change.

**Result 3: two objects with a stochastic common disturbance (the "wind" of Windy Gridworld), stopped at the pilot stage**
- Environment: two objects on a 6×6 map receive the same action. At every step they share an unobserved latent variable (slippery with probability 0.3, in which case an action fails with probability 0.8; otherwise 0.05). In addition, with probability 0.2 a disturbance in one of four directions acts on the whole map (like the wind in Sutton & Barto's Windy Gridworld, Example 6.5), and each object moves one cell that way with probability 0.5. All of these are resampled every step, so the two objects' transitions are correlated. The goal is to have both objects on their target cells at the same time.
- Model: the MLP is used autoregressively (predict object 1, then object 2 given object 1's outcome), which represents the correlated joint transition P(s1', s2' | s1, s2, a).
- Question: when there are many joint outcomes, does sampling become cheaper than value iteration, which sums over all of them? This was not expected to hold in advance.
- Pilot map (10 problems × 20 sequences): pruning, i.e. keeping outcomes in order of probability up to 99% of the mass and renormalizing, cut the outcomes per state and action from about 206 to about 17. The count used is the number of probability-term lookups over 16 iterations: p-bits 183 million, pruned value iteration 91 million, full value iteration 1.12 billion. Sorting for pruning, MLP calls and wall-clock time were not counted. The p-bits were also 5–8 points lower in success (0.21 vs 0.30 at H = L+1). The pre-set criteria (within 3 points, at most one tenth of the terms) could not be met, so no main run was made.

**What we learned**
- Using the MLP's predictions without learning anything, the p-bit backward sampling planned about as well as value iteration in this 8×8 setting, and estimated the reaching probability about as well. The estimate became accurate only once actions were chosen from the replica average and the binary states were resampled every iteration.
- At this size we found no advantage over deterministic exact computation (value iteration). Whether sampling gains in worlds with many more outcomes, or real p-bit hardware gains in speed or energy, remains to be tested. Speed and energy were not measured.
- One unit per state does not scale to three or more objects: on the pilot map, 29 free cells × 9 velocities = 261 states per object, so about 18 million states for three objects.

**Related work**: propagating values backward from the goal: Moore & Atkeson 1993 (prioritized sweeping); stochastic shortest paths: Bertsekas & Tsitsiklis 1991. Planning by sampling instead of summing all outcomes: Kearns et al. 2002 (sparse sampling), RTDP (Barto et al. 1995), UCT (Kocsis & Szepesvári 2006). CEM planning on a learned model: PETS (Chua et al. 2018). Hindsight optimism: Yoon, Fern, Givan & Kambhampati 2008 ("Probabilistic Planning via Determinization in Hindsight", AAAI). p-bits: Camsari et al. 2017; Kaiser & Datta 2021.

Code `code/followup2/` (`plan_a.py` for the slipping maze, `tama2.py` for two objects), results `results/followup2/`, logs `logs/followup2/`. The Result 1 runs used the code before the estimate fix (`wet_pbit2`) was added. The current code runs the fixed version alongside, which changes how random numbers are used, so the same seed gives slightly different numbers. File names such as `wet`, `room` and `tama` are left over from development; the text above uses the standard terms.

## Follow-up 3: action selection inside the p-bit network, with per-state adaptive annealing and a self-stopping rule (2026-12-07 to 12-08)

In Follow-up 2 the p-bits only propagated the reach probability; action selection (argmax) was still done by ordinary computation outside the network. Here **action selection is also a Boltzmann choice inside the network, the temperature is lowered until the policy converges (a shared annealing schedule in Experiment 2, per-state adaptive annealing in Experiment 3), there is no external argmax, and the chosen actions are simply read out at the end.** Everything, including the weighted sums over successor states, the softmax and the temperature, is computed on a CPU in this simulation, so this describes the structure of the computation, not a hardware boundary. We then replaced the hand-set shared schedule with a state-dependent temperature set from each state's estimated uncertainty. This is a software simulation; no p-bit hardware was used. The binary units are p-bit-inspired Bernoulli units with directed (successor → current state) couplings; they do not implement Gibbs sampling of a symmetric Boltzmann machine, and the network is not claimed to reach thermal equilibrium. The coupling is also gated by the action: which transition probabilities a unit reads depends on the action chosen at that state, a higher-order (state × action × successor) interaction. Standard Ising/p-bit chips provide pairwise couplings, so a hardware version would need extra circuitry for this. Pre-set criteria, all development settings and all results are in `plans/PLAN_S9.md`, `plans/PLAN_S10.md` and `plans/PLAN_S11.md` (Japanese).

**Environment: a Windy-Gridworld-style environment with hundreds of successor states per step**
- An $n\times n$ grid ($n=16,24,32$) with 15% obstacles. Actions: stay, up, down, left, right. After the action, a stochastic common disturbance (a generalization of the "wind" in Windy Gridworld, Sutton & Barto, Example 6.5) shifts the agent by $(dx,dy)\in\{-R,\dots,R\}^2$ ($R=10$; $R=8$ for 16×16). The shift follows a discretized Gaussian whose width depends on the local disturbance strength (a smooth random field cut into 6 levels, $\sigma=0.3$ to $4.2$). If the shifted cell is an obstacle or outside, the agent stays where the action alone took it. After merging identical successors there are on average 60–95 and up to about 250 successor states per state and action.
- The goal is a cell plus its 8 neighbours. A problem counts as solved if the goal is reached within $H=\lceil 1.5L\rceil+2$ steps, where $L$ is the shortest path length without disturbance ($L\ge 6$).
- The transition model $\hat P$ is learned by an MLP from random-action data in 20 other maps (disturbance strength → distribution of the shift). All planners use the same learned model; success is measured in the true environment. Value iteration uses all transition probabilities of the learned model and is iterated until the update falls below $10^{-6}$; it is a numerical solution for the learned model, not the optimum of the true environment.

![Windy-Gridworld-style environment (24×24) and the policy settled in the network](figures/fu3_wind_room_en.png)

**Experiment 1: replacing the expected sum by sampling did not pay off at this size**
A p-bit planner in which each replica samples one successor (approximating the expectation with few samples, as in sparse sampling, [Kearns, Mansour & Ng 2002](https://doi.org/10.1023/A:1017932429737)) was compared with exact value iteration and with value iteration that keeps only successors up to 99% cumulative probability (pruned). 24×24, 5 maps, 40 problems × 20 episodes.

| map | value iteration | pruned value iteration (99%) | p-bit, 128 replicas | p-bit, 256 replicas | operations vs pruned (128 / 256) |
|---|---|---|---|---|---|
| 1 | 0.696 | 0.696 | 0.661 | 0.665 | 0.49 / 0.87 |
| 2 | 0.789 | 0.794 | 0.714 | 0.784 | 0.54 / 0.96 |
| 3 | 0.668 | 0.665 | 0.623 | 0.658 | 0.50 / 0.89 |
| 4 | 0.821 | 0.818 | 0.771 | 0.815 | 0.72 / 1.30 |
| 5 | 0.641 | 0.653 | 0.601 | 0.606 | 0.46 / 0.82 |

With 128 replicas the success rate was 3.5–7.5 percentage points lower; with 256 replicas it was close, but the number of operations was not smaller. Under the pre-set criterion (within 3 points at half the operations or less) this was "not met". Sampling can also be done on an ordinary computer.

**A rough energy estimate (multiplication of published numbers, not a measurement).** We multiplied the counted operations by published energies per operation: 0.05 nJ per p-bit update measured on an FPGA and about 20 fJ projected for stochastic MTJs ([arXiv:2503.10302](https://arxiv.org/abs/2503.10302)), and 10 pJ to 1 nJ per multiply-add on an ordinary computer depending on the memory level holding the table (from [Horowitz, ISSCC 2014](https://dblp.org/rec/conf/isscc/Horowitz14)). We optimistically counted one sample as one p-bit update. Against pruned value iteration with 256 replicas, the FPGA numbers give 3.7–6 times *more* energy if the ordinary computer needs 10 pJ per term, 0.48–0.76 times at 100 pJ, and 0.16–0.24 times at 1 nJ. The MTJ projection gives 0.12–0.18 times. Any advantage depends entirely on the hardware numbers. `code/followup3/energy.py`, `results/followup3/many_outcomes_sampling/energy.json`.

**Experiment 2: converging the policy with a shared annealing schedule**
- Each state $s$ has $K$ binary p-bits $w_k(s)$ that represent reaching the goal (replicas, as in Follow-up 2) and one categorical action-selection unit choosing one of 5 actions (one-hot winner-take-all, not 5 independent bits). The action unit reads the time average of $w$ at each action's successors and selects one action from a Boltzmann distribution (softmax) at temperature $T$. Disturbance outcomes are independent across replicas, while the action of a state is shared by all its replicas (to avoid the hindsight bias of each replica choosing its best action after seeing its outcome; Follow-up 2, Result 2). $T$ falls geometrically from 0.05 to 0.0005 over 3000 steps; the answer is the action selected most often in the last 20%. $K=8$, discount factor $\gamma=0.95$. Formulas below.
- Baseline: discounted value iteration on the same learned table with the same $\gamma$ (all transition probabilities, iterated to a $10^{-6}$ update tolerance). In Experiment 3 value iteration also uses the size-dependent $\gamma$. The closer $\gamma$ is to 1, the longer the effective horizon relative to $H$, and the more iterations are needed.
- 24×24, 5 maps, 30 problems × 20 episodes: success differences +1.8, +0.3, −0.2, −1.8, −0.7 percentage points. 93–96% of the selected actions were also optimal (or within 0.1% of optimal) for value iteration. Under the pre-set criterion (all 5 maps within 3 points), **comparable to value iteration** without an external argmax in the per-step action selection.
- Steps needed: we shrank the whole schedule by the same factor (375 / 750 / 1500 / 3000 / 6000) and found the shortest that keeps both action agreement ≥ 0.93 and success within 3 points (maps 1 and 2). 16×16 needed 1500, 24×24 needed 3000, 32×32 more than 3000 and at most 6000. **For the three sizes tested, the number of steps needed with a shared schedule grew roughly in proportion to the map area.**

**Experiment 3: per-state adaptive annealing and a self-stopping rule**
We decided not to use a fixed schedule. Quantities that had been fixed were replaced by quantities the network measures itself, or by ratios to the map side length.
- Temperature: $T_s=0.5\times$ the nominal standard error of the state's time-averaged action inputs, computed as if the $K n_s$ samples were independent (they are correlated in time and across states, so this is an uncertainty proxy, not a calibrated error). The temperature falls as the estimate stabilizes. Where the action inputs differ by more than this uncertainty, the choice settles early; where they differ little, small changes in the estimates can still switch it, but the temperature still falls as $n_s$ grows, so such states are not guaranteed to keep fluctuating.
- Averaging length: each state has $n_s$, increased by 1 per step while stable (the temperature falls) and reset to 20 when a fast average departs from the slow one by more than $\sqrt{2\ln(n_s N)}$ standard errors (reheating). This threshold moves with the waiting time and the map size. It is a heuristic based on the maximum of $N$ independent Gaussians being about $\sqrt{2\ln N}$ standard deviations; it does not guarantee a false-reheat rate in this correlated network.
- Discount factor and replicas: $\gamma=1-1/(2n)$, $K=n$ ($n$ the side length). With $\gamma$ fixed at 0.95 the reach probability decays before crossing a 32×32 map.
- Stopping rule: $K$ rollouts (Monte Carlo trials that follow the current policy on the learned model) run from the start and return to the start on reaching the goal or with probability $1-\gamma$. Only states the rollouts visit often (at least 5% of the most-visited state's count) are watched. A policy change counts as meaningful only if its improvement exceeds that state's nominal standard error; then the rollouts are returned to the start and their counts restart. The visit counts that decide which states are watched are a smoothed history (up to 500 steps) and are not reset. The network stops when (a) the time since the last meaningful change is at least the time before it (and at least 40 steps), and (b) the rollouts' goal-reaching rate agrees with the network's own estimate of the discounted reach probability at the start, $m(s_0)$, within two nominal binomial standard errors (a heuristic, not an exact interval), and that error is at most 10% of $m(s_0)$. Both are discounted quantities on the learned model, not the true-environment probability of reaching the goal within $H$. The cap is 8000 steps.
- These were designed while looking at maps 1–3, so maps 1–3 are not held out. After fixing the design and the criteria, we evaluated on maps 4–6, which had never been used.

Criteria (fixed before the main runs): main, in all 9 map-size combinations the success rate is within 3 percentage points of value iteration (same $\gamma$) and the network stops by itself in at least 90% of problems. Secondary 1, the median number of steps to stop is at most half the steps that were sufficient for the shared schedule (1500 / 3000 / 6000). Secondary 2, the 32×32 median is at most twice the 16×16 median.

Results (15 problems × 10 episodes per map; success network / value iteration, difference in percentage points with a 95% bootstrap interval (resampling problems, each with its 10 episodes), median steps to stop, share of problems where the network stopped by itself):

| size | maps 1–3 (used in development) | maps 4–6 (held out) |
|---|---|---|
| 16×16 | 0.793/0.800 −0.7 [−4.7, +4.0] (426, 80%); 0.773/0.760 +1.3 [−2.7, +6.7] (576, 73%); 0.813/0.820 −0.7 [−4.7, +2.7] (258, 100%) | 0.833/0.840 −0.7 [−4.0, +2.7] (423, 87%); 0.733/0.733 0.0 [−3.3, +4.0] (382, 100%); 0.867/0.893 −2.7 [−8.0, +2.0] (470, 100%) |
| 24×24 | 0.640/0.567 +7.3 [0.0, +14.0] (352, 100%); 0.680/0.693 −1.3 [−11.3, +7.3] (530, 93%); 0.680/0.660 +2.0 [−4.0, +7.3] (398, 100%) | 0.813/0.827 −1.3 [−6.7, +4.0] (378, 93%); 0.667/0.667 0.0 [−8.0, +6.7] (400, 100%); 0.720/0.727 −0.7 [−9.3, +8.0] (592, 100%) |
| 32×32 | 0.800/0.813 −1.3 [−6.0, +3.3] (331, 100%); 0.820/0.767 +5.3 [+1.3, +8.7] (524, 100%); 0.740/0.773 −3.3 [−8.7, +2.0] (298, 100%) | 0.673/0.673 0.0 [−5.3, +5.3] (437, 100%); 0.667/0.647 +2.0 [−3.3, +6.7] (352, 100%); 0.867/0.887 −2.0 [−8.7, +4.7] (463, 100%) |

The median of the per-map medians is 426 / 398 / 331 steps for 16×16 / 24×24 / 32×32 (maps 1–3) and 423 / 400 / 437 (maps 4–6). Action agreement with value iteration was 0.88–0.96; value iteration needed 60–167 sweeps. Per-problem results are in `per_problem` of each `result.json`; `code/followup3/summarize_fu3.py` prints this table.

![Update steps until stopping](figures/fu3_ticks_en.png)

**A bug found in review and fixed before these numbers.** In the first version, when the rollout counts were restarted after a meaningful policy change, the rollouts themselves were not returned to the start, so rollouts partly run under the old policy were counted for the new one. An external review (ChatGPT) pointed this out; we fixed one line in `settle_adapt` and reran all 18 maps with the same random seeds. All numbers in the table come from the fixed implementation; the earlier numbers are kept for transparency in `results/followup3/before_walker_fix/` (one map per set more than 3 points below (−5.3, −4.0); medians 348 / 598 / 320 and 344 / 421 / 278).

- Main: **not met** in either set. The 3-point margin was fixed in advance, but whether it was one-sided (not more than 3 points below value iteration) or two-sided was not written down. We read it as a one-sided descriptive margin; no formal non-inferiority test was done. In the held-out maps all 9 were within ±3 points (−2.7 to +2.0). In the development maps 8 of 9 were no more than 3 points below and one was 3.3 below; read two-sided, 6 of 9 pass (+7.3 and +5.3 are above). The self-stopping share was below 90% in 16×16 (73% and 80% in maps 1–3, 87% in map 4). The 95% bootstrap intervals are wider than ±3 points for every map, so these results do not establish that the difference lies within the margin; more independent problems would be needed. Differences above +3 are read as "comparable", not "better".
- Secondary 1: met. The medians are about 1/3 (16×16) to 1/14 (32×32) of the shared-schedule steps. However, the shared-schedule numbers were measured with $\gamma=0.95$ and $K=8$, so this is not a like-for-like comparison.
- Secondary 2: met. The median number of synchronous update steps did not grow between 16×16 and 32×32 (4 times the area). This does not mean constant total computation: the work per step grows with the number of states, successors and replicas, and $\gamma$ and $K$ also change with the map size.

**What this shows and what it does not**
- In this small environment, a network of stochastic binary units selected actions, adjusted its own temperatures, stopped, and reached success rates broadly comparable to value iteration on the same learned table, without an external annealing schedule or an external argmax (in our reading). The number of update steps before stopping did not grow with the map size up to 32×32. The pre-set main criterion was not met (self-stopping below 90% in some 16×16 maps).
- **No speed or energy advantage is shown.** Counted in steps, value iteration needs 60–167 sweeps, fewer than the network's medians of 258–592 steps. On an ordinary computer each network step is also heavier: the binary p-bits sum over all successors of the chosen action per replica, and the action units sum over the successors of all 5 actions. Simulated on a CPU the network is several times slower than value iteration. An advantage is possible only on hardware where all units update in parallel and the weighted sums happen physically, which we did not test.
- The stopping decision uses network-wide quantities (the most-visited state, whether a meaningful change occurred, the rollouts' reaching rate). It is a simple readout, but not a local per-state decision.
- In 16×16 maps up to 27% of problems did not stop by themselves before the cap (all problems stopped in 32×32). The cause was not known here; it is diagnosed in Follow-up 4. Two candidates: states far from the goal start with $m$ near 0, so states the reach probability has not yet reached look stable, and the stopping rule cannot tell them from converged states; and in 16×16 there are only $K=16$ rollouts, so the estimate in (b) is noisy and the agreement test passes less often.
- Action selection is a Boltzmann policy, the same form as in entropy-regularized reinforcement learning ([Ziebart et al. 2008](https://www.ri.cmu.edu/publications/maximum-entropy-inverse-reinforcement-learning), [Haarnoja et al. 2017](https://arxiv.org/abs/1702.08165)). The update, however, is not soft value iteration: the binary p-bits $w$ estimate the discounted reach probability under the current stochastic policy, and no log-sum-exp soft Bellman backup is used. What is new is only the arrangement: action units reading time averages of binary units, disturbance outcomes independent across replicas with shared actions, per-state temperatures, and the stopping rule.
- The only baseline is value iteration. We did not run sampling-based or selective-update planners on the same model (RTDP, Labeled RTDP, MCTS/UCT, Boltzmann policy iteration), nor a conventional convergence-based stopping rule. The network updates all states, including ones never reached from the start.
- The statistics are limited: 15 problems per map, each with 10 episodes (the 10 episodes of one problem are not independent problems), and one network seed per problem.
- Only up to 32×32 (about 900 states). Ordinary computers solve this size easily.

**Formulas** (code: `settle` in `s10.py`, `settle_adapt` in `s11.py`, `vi_disc` in `s10.py`)

Symbols:

| symbol | meaning |
|---|---|
| $s$ | state (non-obstacle cell); $N$ is the number of states |
| $a$ | action (stay, up, down, left, right) |
| $j$ | disturbance shift $(dx,dy)$ |
| $\hat P(j\mid s,a)$ | shift probability learned by the MLP |
| $s'(s,a,j)$ | successor state |
| $G$ | set of goal states |
| $k=1,\dots,K$ | replica |
| $t$ | update step |
| $w_{k,t}(s)\in\{0,1\}$ | binary p-bit representing reaching the goal |
| $m_t(s)$ | time average of $w$ (estimate of the discounted reach probability) |
| $n_{s,t}$ | averaging length |
| $T_t(s)$ | action-selection temperature |
| $\gamma$ | discount factor |

Action input (`Q = (pr * m[idx]).sum(-1)`):

$$
Q_t(s,a)=\sum_j \hat P(j\mid s,a)\,m_t\big(s'(s,a,j)\big)
$$

Action (a Boltzmann policy shared by all replicas):

$$
a_t(s)\sim\mathrm{softmax}_a\!\left(\frac{Q_t(s,a)}{T_t(s)}\right)
$$

Experiment 2: $T_t=T_0\,(T_1/T_0)^{t/(\mathrm{ticks}-1)}$, the same for all states. Experiment 3: $T_t(s)=c\,\sigma_t(s)$ with $c=0.5$ and

$$
\sigma_t(s)=\frac{1}{5}\sum_a\sqrt{\frac{Q_t(s,a)\big(1-Q_t(s,a)\big)+1/(Kn_{s,t})}{Kn_{s,t}}}
$$

The $1/(Kn_{s,t})$ term in the numerator is a floor that keeps $T>0$ when $Q$ is 0 or 1.

Update of the binary p-bits $w$ ($w=1$ on $G$; sampled independently per replica; `p = gamma*(pp[None]*w[:, ii]).sum(-1)`):

$$
\Pr\big[w_{k,t+1}(s)=1\,\big|\,w_{k,t},\,a_t(s)\big]=\gamma\sum_j \hat P\big(j\mid s,a_t(s)\big)\,w_{k,t}\big(s'(s,a_t(s),j)\big)
$$

This has the same distribution as sampling one shift $j$ per replica and copying the successor's value with probability $\gamma$. All states are updated synchronously from the previous step's values.

Time average, with $\bar x_{t+1}(s)=\frac1K\sum_k w_{k,t+1}(s)$:

$$
m_{t+1}(s)=m_t(s)+\frac{\bar x_{t+1}(s)-m_t(s)}{n_{s,t}}
$$

Experiment 2: $n_{s,t}=200$ (an exponential moving average). Experiment 3 also keeps a fast average $f_{t+1}(s)=f_t(s)+(\bar x_{t+1}(s)-f_t(s))/20$ (an exponential moving average with time constant 20); $n_{s,t+1}=\min(n_{s,t}+1,\,2000)$ while stable, and if

$$
\big|f_{t+1}(s)-m_{t+1}(s)\big|>\sqrt{2\ln(n_{s,t}N)}\;\sigma_{f,t+1}(s),\qquad
\sigma_{f,t+1}(s)=\sqrt{\frac{f_{t+1}(s)\big(1-f_{t+1}(s)\big)+1/(20K)}{20K}},
$$

then $n_{s,t+1}=20$ and $m_{t+1}(s)\leftarrow f_{t+1}(s)$ (reheating). Initial values: $m_0=f_0=\mathbb 1[s\in G]$, $n_{s,0}=20$.

Answer: the action selected most often recently (Experiment 2: last 20% of steps; Experiment 3: a decaying count over $\min(n_s,50)$ steps).

If the policy were fixed and the averages exact, the expectation of $w$ would satisfy the discounted policy-evaluation equation for that policy, so $m$ estimates the discounted reach probability. Because the policy itself keeps changing, the network does not run value-iteration sweeps; what it shares with value iteration is this fixed-policy relation.

Baseline (value iteration, `vi_disc`):

$$
V_{i+1}(s)=\max_a\ \gamma\sum_j \hat P(j\mid s,a)\,V_i\big(s'(s,a,j)\big),\qquad V_i(s)=1\ (s\in G)
$$

starting from $V_0=\mathbb 1[s\in G]$ until $\max_s|V_{i+1}(s)-V_i(s)|<10^{-6}$.

Borrowed: value iteration and policy evaluation (Bellman equation), the Boltzmann policy (as in entropy-regularized RL), exponential moving and running averages, and the $\sqrt{2\ln N}$ size of the largest of $N$ independent Gaussians (used as a heuristic). Our own: putting these into binary p-bits with replicas and shared actions, the per-state temperature and averaging length, and the stopping rule.

**Related work**: sparse sampling ([Kearns, Mansour & Ng 2002](https://doi.org/10.1023/A:1017932429737)); MDP policies mapped to spins of a K-spin Hamiltonian for quantum annealing and QAOA (Jones, Graf, Kapit & Jones, "K-spin Hamiltonian for quantum-resolvable Markov decision processes", [arXiv:2004.06040](https://arxiv.org/abs/2004.06040), 4–8 states; it minimizes a Hamiltonian over whole policies rather than updating each state with its own temperature); planning by policy inference (Tolpin, "MDP Planning as Policy Inference", [arXiv:2602.17375](https://arxiv.org/abs/2602.17375)); control as inference ([Levine 2018](https://arxiv.org/abs/1805.00909)); "Ising Machines for Model Predictive Path Integral-Based Optimal Control" ([arXiv:2512.15533](https://arxiv.org/abs/2512.15533); trajectory sampling rather than a per-state policy); maximum-entropy IRL and soft value iteration ([Ziebart et al. 2008](https://www.ri.cmu.edu/publications/maximum-entropy-inverse-reinforcement-learning)); energy-based policies ([Haarnoja et al. 2017](https://arxiv.org/abs/1702.08165)); adaptive cooling schedules that set the cooling rate from the observed spread of the cost, for the whole system ([Huang, Romeo & Sangiovanni-Vincentelli, ICCAD 1986](https://cir.nii.ac.jp/crid/1572824499061055488)) and fast re-annealing (Ingber, "Very fast simulated re-annealing", 1989); inhomogeneous transverse-field driving in quantum annealing, where spins are annealed at different times in an order fixed in advance (Susa et al., JPSJ 2018, [arXiv:1801.02005](https://arxiv.org/abs/1801.02005)); prioritized sweeping ([Moore & Atkeson 1993](https://doi.org/10.1007/BF00993104)); RTDP ([Barto, Bradtke & Singh 1995](https://dblp.org/rec/journals/ai/BartoBS95.html)) and Labeled RTDP ([Bonet & Geffner 2003](https://aaai.org/papers/icaps-03-002-labeled-rtdp-improving-the-convergence-of-real-time-dynamic-programming/)), which labels states as solved once their residual is small, a per-state convergence test close in spirit to our per-state annealing; p-bits ([Camsari, Faria, Sutton & Datta, PRX 2017](https://arxiv.org/abs/1610.00377); [Borders et al., Nature 2019](https://doi.org/10.1038/s41586-019-1557-9); massively parallel probabilistic computing on FPGAs, Aadit et al., Nature Electronics 2022) and p-bit hardware ([arXiv:2503.10302](https://arxiv.org/abs/2503.10302); one million p-bits, [arXiv:2606.25313](https://arxiv.org/abs/2606.25313)). Each component exists in prior work. In the literature we reviewed, we did not find a directly comparable study that combines a state-dependent, uncertainty-based temperature, stochastic action selection inside the network and an adaptive stopping rule for closed-loop planning in a stochastic gridworld, compared with value iteration on the same model. Site-dependent and adaptive annealing schedules do exist (see above); this is a limited literature observation, not a claim of priority.

**Hand-set numbers in this follow-up**: obstacle share 15%; 6 disturbance levels and their σ; $R$; probability floor 1e-4; step limit $\lceil 1.5L\rceil+2$; $c=0.5$; initial averaging length 20, cap 2000; readout window 50; rollouts watch states with ≥ 5% of the maximum visits; agreement within 2 standard errors and at most 10% of the estimate; period without meaningful change ≥ 1 × the time before it; $\gamma=1-1/(2n)$; $K=n$; cap of 8000 steps. Experiment 2 only: $\gamma=0.95$, $K=8$, 3000 steps, $T$ 0.05 → 0.0005, averaging length 200. There are no word lists or lists of answers.

**Reproduce** (CPU, NumPy only; comments in the code are in Japanese):

```bash
cd code/followup3
OMP_NUM_THREADS=1 python s11.py --size 16 --rooms 1 --nq 15 --rep 10 --out /tmp/fix16 \
  --set '{"mode":"adapt","c":0.5,"stop_rule":"decision","fwd":true,"scale":true,"Kper":1.0,"consist":true,"min_ticks":0}'
# about 2 minutes on one core; reproduces results/followup3/s11_fix_n16_r1/result.json (use --size 24/32, --rooms 4,5,6 for the others)
OMP_NUM_THREADS=1 python s10.py --rooms 1 --nq 30 --rep 20 --out /tmp/settle   # Experiment 2, shared schedule, 24x24
OMP_NUM_THREADS=1 python s9.py --rooms 1 --nq 40 --rep 20 --out /tmp/s9 --set '{"n":24,"R":10,"levels":[0.3,0.8,1.5,2.3,3.2,4.2],"methods":["true_vi","vi_full","vi_keep","pbit_sK128","pbit_sK256"]}'   # Experiment 1
python energy.py ../../results/followup3/many_outcomes_sampling/result.json   # energy estimate
python make_figures_fu3.py   # figures (needs matplotlib)
```

Code `code/followup3/` (`s9.py` environment and sampling planner, `s10.py` shared-schedule network, `s11.py` per-state adaptive annealing, `energy.py`, `make_figures_fu3.py`), results `results/followup3/` (`settle_uniform_*` Experiment 2, `uniform_sweep_*` step sweep, `adaptive_first_*` first adaptive version, `s11_fix_*` maps 1–3, `s11_hold_*` maps 4–6, `before_walker_fix/` the same before the bug fix), logs `logs/followup3/`, Colab `colab/followup3_colab.ipynb` ([open in Colab](https://colab.research.google.com/drive/12HXSY8NpwHFf4JU3mOcLE0JBAH6a8MxR); the same code, run all cells from the top; a quick check in the first run cell reproduces 16×16 map 3 exactly). File and function names still contain words such as wet, walker and room for historical reasons; they refer to the binary p-bits $w$, rollouts and maps.

## Follow-up 4: when should the network stop? Its own stopping rule compared with fixed budgets and standard convergence tests (2026-12-09)

**Main result.** On held-out maps, a per-state value-change test (each state compares the change of its own value estimate over 20 steps with a fraction $\varepsilon=0.3$ of that value, plus one shared "any state still changing" signal) stopped in 99–100% of problems, lost about 0.3 percentage points of exact success relative to value iteration, and needed no retuning across the three tested sizes (16×16 to 32×32). It performed about the same as the windowed value-change test that uses the start state's value as the scale; it is not an improvement over it. A fixed step budget tuned on 16×16 stopped too early in 42% of held-out 32×32 problems. A rule that stops at a requested accuracy $\delta$ met its empirical error criterion with $\delta=0.05$ in 96–100% of stopped held-out problems, but did not stop within the step cap in 26–43% of problems on the larger maps. The Follow-up 3 rule did not meet its pre-set criteria; about one fifth of problems never stopped, and we traced why. All results are CPU simulations; no hardware speed or energy advantage is claimed.

![Share of problems where the stop failed on held-out maps](figures/fu4_failures_en.png)

Follow-up 3 used a stopping rule of our own and compared it with nothing else. A reviewer asked for the obvious comparison: a fixed number of update steps, and the convergence tests that are standard for value iteration and Markov chain Monte Carlo. Here **the network is exactly the final form of Follow-up 3 and is not changed; only the stopping rule changes.** For each problem we run the network once, without stopping, up to a cap of 4,096 synchronous update steps, and record on that single run the step at which every rule would have stopped and the greedy policy read out at that step. All single-network rules therefore see the same random numbers and the same trajectory. Split R-hat needs independent chains: the $K$ replicas inside one network are not independent (they share the action chosen at each state and read the same running estimates), so R-hat uses 3 more networks with other seeds, its cost is counted as 4 network updates per step, and the policy evaluated at its stop is that of the main network. Success is not sampled: for the policy read out at the stop, we compute from the true transition table the exact finite-horizon probability of reaching the goal within the step limit $H$, and compare it with the same quantity for value iteration on the same learned table. Everything is a CPU simulation; costs are counted in network update steps (network-update-equivalent for R-hat), not seconds, and no speed or energy advantage is claimed.

The environment, maps, problems and network are those of Follow-up 3 (Windy Gridworld-style maps, 16×16, 24×24 and 32×32; $\gamma=1-1/(2n)$, $K=n$ replicas). Maps 1–6 (30 problems each, 180 per size) were used to build and compare rules. Maps 7–9 (30 problems each, 90 per size) were held out and run once, with criteria written before the run (`plans/PLAN_S15_heldout_rooms7-9.md`, Japanese).

**Why success alone cannot separate the rules.** In a pilot run the exact success of the greedy policy reached the value-iteration level long before the whole policy agreed with value iteration: the states on the way to the goal settle early, and the actions that keep changing are at states that hardly matter. So we also record $t_{\text{reach}}$, the first step from which the exact success stays within 0.01 of the value-iteration level until the end of the run (known only in hindsight; median 440, 610 and 1,010 steps for 16, 24 and 32 on maps 1–6). The main measures are: cost (the stop step; ×4 for R-hat, which needs 4 networks), the share of problems stopped too early (success more than 0.01 below value iteration at the stop), the mean loss of success in percentage points, and the share of problems that never stopped before the cap.

**Stopping rules compared** (formulas below)

| rule | stops when | knob |
|---|---|---|
| fixed budget | step $B$ is reached | $B$ = 64 … 4096 |
| windowed value change (inspired by the value-iteration stopping test; not the one-step Bellman residual) | the largest change of $m$ over the last 20 steps is below $\varepsilon(1-\gamma)/(2\gamma)\cdot m(s_0)$ | $\varepsilon$ = 0.3, 0.1, 0.03, 0.01 |
| split R-hat (4 independent networks) | split $\hat R$ of the raw replica averages is below a threshold at every state | 1.1, 1.05, 1.01 |
| patience (constant waiting time) | no meaningful policy change for $P\cdot 20$ steps, and the Follow-up 3 agreement test passes | $P$ = 2 … 64 |
| collapsing bound (waiting time shrinks with elapsed time) | no meaningful policy change for $L^2/(L+t)$ steps, $L=P\cdot 20$, and the agreement test passes | $P$ = 2 … 64 |
| Follow-up 3 rule | no meaningful policy change for at least as long as the time before the last change, and the agreement test passes | none |
| **per-state settling** (new) | at every state, $m$ changed by at most $\varepsilon(1-\gamma)/(2\gamma)\cdot m(s)$ over the last 20 steps | $\varepsilon$ |
| **accuracy target** (new) | at every state, the estimated remaining drift plus noise of $m(s)$ is at most $\delta\cdot m(s)$ | $\delta$ = the accuracy asked for |

The collapsing bound follows sequential-sampling models of decision making, in which a decision bound that falls over time is optimal when time is costly ([Drugowitsch et al. 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3329788); [Tajima et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4992126)). The Follow-up 3 rule is the opposite: the required quiet period grows with time.

**Experiment 1: comparison on maps 1–6** (`results/followup4/s12_compare/`, 540 problems)

Criteria written before the run (`plans/PLAN_S12.md`, Japanese): (Main 1) at the same mean cost, the Follow-up 3 rule has at least the success of the fixed-budget curve (linear interpolation) in at least 7 of 9 map groups; (Main 2) each rule with a knob is tuned on 16×16 (the cheapest setting whose mean loss is not above the Follow-up 3 rule's), carried unchanged to 24×24 and 32×32, and we say "only the Follow-up 3 rule carries across sizes" only if some carried rule then loses at least 3 points more than the Follow-up 3 rule.

| rule (knob tuned on 16×16) | 16×16: cost / early / never stopped / mean loss | 24×24 | 32×32 |
|---|---|---|---|
| fixed budget 1024 | 1024 / 5% / 0% / 0.28 pt | 1024 / 19% / 0% / 1.07 pt | 1024 / 26% / 0% / 1.33 pt |
| fixed budget 2048 (reference) | 2048 / 4% / 0% / 0.14 pt | 2048 / 3% / 0% / 0.25 pt | 2048 / 7% / 0% / 0.56 pt |
| value change, $\varepsilon=0.3$ | 778 / 8% / 0% / 0.33 pt | 1429 / 3% / 0% / 0.27 pt | 2066 / 4% / 1% / 0.26 pt |
| split R-hat ≤ 1.01 (cost ×4) | 7832 / 3% / 0% / 0.13 pt | 10503 / 2% / 1% / 0.14 pt | 12235 / 2% / 2% / 0.16 pt |
| patience, $P=8$ | 1035 / 16% / 12% / 0.44 pt | 920 / 15% / 2% / 0.61 pt | 943 / 22% / 2% / 0.81 pt |
| collapsing bound, $P=32$ | 1564 / 9% / 24% / 0.29 pt | 1181 / 11% / 5% / 0.45 pt | 1140 / 18% / 3% / 0.70 pt |
| Follow-up 3 rule | 1414 / 16% / 21% / 0.46 pt | 1724 / 8% / 22% / 0.39 pt | 1843 / 6% / 18% / 0.37 pt |

Cost is the mean stop step (problems that never stopped count as 4,096). Mean value-iteration success: 0.83, 0.70, 0.75.

- **Main 1 was not met.** The Follow-up 3 rule was at or above the fixed-budget curve in 8 of 18 map–size pairs (the criterion was written for 9 groups; here there are 6 maps × 3 sizes). Where it was below, the gap was at most 0.35 points. A revision of the plan written after the pilot (in `PLAN_S12.md`) proposed comparing waiting time at equal early-stop rates instead; we report Main 1 in its original form and show waiting and early stops in the tables.
- **Main 2 was not met.** No carried rule lost 3 points more than the Follow-up 3 rule. The largest effect is the fixed budget: tuned on 16×16 (1024 steps), it stopped too early in 5%, 19% and 26% of problems as the map grew.
- About one fifth of problems never stopped under the Follow-up 3 rule, at every size. (Follow-up 3 reported that every 32×32 problem stopped; that was with a cap of 8,000 steps and 15 problems per map. Here the cap is 4,096.) The windowed value-change test with $\varepsilon=0.3$ was cheaper at 16×16 and 24×24, stopped in 99–100% of problems, and lost less.
- R-hat with the recommended 1.01 was the most accurate but cost 5–7 times as much as the Follow-up 3 rule, because it needs 4 independent networks. Looser thresholds stopped too early in 27–56% of problems.
- Patience and the collapsing bound were cheaper, but their early-stop share grew with map size. Both keep the Follow-up 3 agreement test, so they inherit part of its non-stopping (24% for the collapsing bound at 16×16); the tuned settings were compromises.

**Why the Follow-up 3 rule did not stop** (`code/followup4/diag_nonstop.py`, 12 non-stopping problems re-run with the same seeds, `results/followup4/s12_nonstop_diagnosis/`). Follow-up 3 left this cause open.
- 16×16 (4 problems): meaningful policy changes ended early (last at step 138–740). The rule failed because the agreement test between the forward rollout estimate and the backward estimate $m(s_0)$ held in only 0–2% of steps. Its tolerance is two standard errors of the rollout estimate, which shrinks as rollouts accumulate, so a small persistent difference between the two estimates fails the test more and more often: the longer it waits, the stricter it gets.
- 24×24 and 32×32 (8 problems): meaningful changes continued after step 1,024 (12–46 changes at 21–100 states). At the states that changed most often, the two best actions differ by 0–0.3% under value iteration: near-ties that keep flipping. The agreement test also held in only 15–39% of steps.
- The value-change test with $\varepsilon=0.3$ stopped in 107 of the 108 problems on which the Follow-up 3 rule never stopped.

**Experiment 2: per-state settling** (`results/followup4/s13_local/`, same 540 problems and seeds)

The windowed value-change test looks like a global computation, but it is an "all states below threshold" test: each state compares its own change with a threshold, and one shared signal says whether any state is still above it. The only other global quantity it uses is $m(s_0)$, which must be broadcast to every state. Here each state uses its own value $m(s)$ as the scale instead, so nothing is broadcast; the only network-wide signal left is the OR of the per-state flags. A first version compared a fast average with the slow one; the fast average's own noise was above the threshold and it never stopped, so the delayed difference of the slow average is used.

| rule | 16×16: cost / early / never stopped / mean loss | 24×24 | 32×32 |
|---|---|---|---|
| per-state settling, $\varepsilon=3$ | 214 / 55% / 0% / 3.36 pt | 425 / 52% / 0% / 2.34 pt | 585 / 48% / 0% / 2.33 pt |
| per-state settling, $\varepsilon=1$ | 384 / 35% / 0% / 1.68 pt | 778 / 28% / 0% / 1.01 pt | 1129 / 23% / 0% / 0.77 pt |
| **per-state settling, $\varepsilon=0.3$** | 811 / 7% / 0% / 0.31 pt | 1534 / 2% / 0% / 0.27 pt | 2213 / 3% / 1% / 0.24 pt |
| per-state settling, $\varepsilon=0.1$ | 1766 / 3% / 0% / 0.15 pt | 3652 / 0% / 61% / 0.08 pt | 4090 / 2% / 99% / 0.11 pt |
| value change, $\varepsilon=0.3$ (Experiment 1) | 778 / 8% / 0% / 0.33 pt | 1429 / 3% / 0% / 0.27 pt | 2066 / 4% / 1% / 0.26 pt |

With $\varepsilon=0.3$ the per-state rule behaves like the windowed value-change test (within noise): it needs 4–7% more steps (811 → 1,534 → 2,213), and in exchange $m(s_0)$ no longer has to be broadcast. Its cost grows with the map with no retuning. **The value $\varepsilon=0.3$ was chosen after seeing Experiment 1** (the best of the listed values), so it was checked on held-out maps (Experiment 4).

**Experiment 3: stopping at a requested accuracy** (`results/followup4/s14_target/`, maps 1–6)

$\varepsilon$ has no meaning of its own. The accuracy-target rule replaces it with a quantity that has one: $\delta$, the relative accuracy we want for the value estimate $m(s)$ at every state. Each state keeps a second running average of the same input with half the averaging length. While the input still drifts, the shorter average leads, and the lag of $m$ is about twice the gap between the two (the trend estimate of double exponential smoothing). The part of the gap expected from noise alone is subtracted. The rule stops when, at every state, the remaining lag plus the estimate's own noise is at most $\delta\, m(s)$. **The rule estimates a remaining-error budget; it is not a confidence guarantee or an error bound.** We check afterwards, against value iteration, whether the actual error met $\delta$: the measure is the share of stopped problems in which the 90th percentile of the relative error over states is at most $\delta$.

A first version estimated the contraction ratio from two successive changes (the a-posteriori bound $q/(1-q)\,\lVert\Delta\rVert$ of a contraction); noise kept the ratio near 1 and it almost never stopped, so it was dropped.

| $\delta$ | stopped (16 / 24 / 32) | error target met (16 / 24 / 32) | mean cost | mean loss |
|---|---|---|---|---|
| 0.1 | 100% / 100% / 100% | 96% / 98% / **67%** | 755 / 1417 / 1257 | 0.43 / 0.39 / 1.08 pt |
| 0.05 | 98% / 69% / 70% | 100% / 100% / 99% | 2452 / 3516 / 3407 | 0.11 / 0.07 / 0.13 pt |
| 0.03 | 57% / 12% / 17% | 97% / 100% / 100% | 3717 / 4041 / 4024 | 0.11 / 0.06 / 0.11 pt |

**Experiment 4: held-out maps 7–9** (`results/followup4/s15_heldout/`, 270 problems, run once; nothing was changed after seeing the results)

Criteria fixed before the run: (A) the accuracy target is met (90th-percentile relative error ≤ $\delta$) in at least 90% of stopped problems; (B) $\delta=0.1$ stops in at least 95% of problems ($\delta=0.05$: stop rate only reported); (C) per-state settling with $\varepsilon=0.3$ never stops in at most 2% of problems and loses at most 0.5 points on average.

| rule | 16×16: cost / early / never stopped / mean loss | 24×24 | 32×32 |
|---|---|---|---|
| accuracy target $\delta=0.1$ | 828 / 4% / 0% / 0.26 pt | 1304 / 10% / 0% / 0.43 pt | 1476 / 32% / 0% / 1.91 pt |
| accuracy target $\delta=0.05$ | 2588 / 1% / 1% / 0.06 pt | 3457 / 2% / 26% / 0.14 pt | 3607 / 0% / 43% / 0.10 pt |
| per-state settling, $\varepsilon=0.3$ | 844 / 8% / 0% / 0.29 pt | 1461 / 9% / 0% / 0.36 pt | 2303 / 7% / 1% / 0.33 pt |
| value change, $\varepsilon=0.3$ | 818 / 8% / 0% / 0.31 pt | 1418 / 8% / 0% / 0.59 pt | 2116 / 8% / 0% / 0.35 pt |
| Follow-up 3 rule | 1066 / 12% / 11% / 0.38 pt | 1722 / 11% / 19% / 0.45 pt | 2192 / 6% / 30% / 0.34 pt |
| fixed budget 1024 | 1024 / 6% / 0% / 0.28 pt | 1024 / 22% / 0% / 0.65 pt | 1024 / 42% / 0% / 1.74 pt |
| fixed budget 2048 | 2048 / 2% / 0% / 0.10 pt | 2048 / 9% / 0% / 0.62 pt | 2048 / 12% / 0% / 1.08 pt |

- (A) $\delta=0.1$: 90%, 100%, **72%** (not met at 32×32). $\delta=0.05$: 100%, 100%, 96% (met).
- (B) $\delta=0.1$ stopped in every problem (met).
- (C) per-state settling, $\varepsilon=0.3$: never stopped in 0%, 0%, 1%; mean loss 0.29, 0.36, 0.33 points (met).

**What this shows and what it does not**

- A stopping rule made of one comparison per state plus one shared "any state still changing" signal stopped in 99–100% of problems on held-out maps, lost about 0.3 points of success on average, and its cost grew with the map without retuning. It is the windowed value-change test with each state's own value as the scale. **It is not better or faster than that test**; the two are about equal (it needed 3–9% more steps on held-out maps). This supports transfer across the three tested sizes, not to arbitrary sizes.
- Here a fixed budget tuned on one size did not carry over reliably: 1,024 steps stopped too early in 6%, 22% and 42% of held-out problems as maps grew.
- With $\delta=0.05$ the requested accuracy was met in 96–100% of stopped problems, but many problems did not stop within 4,096 steps at 24×24 and 32×32 (26% and 43%), so the cap decides the cost there. With $\delta=0.1$ the actual error at 32×32 was larger than requested in about 30% of problems (67% and 72% met). The noise model behind the rule treats successive replica averages as independent and the drift as linear over the window; neither holds exactly, and we did not correct for it.
- $\varepsilon=0.3$ was chosen after seeing Experiment 1; it held on held-out maps, but it is still a chosen number. $\delta$ states a target, but whether the target is met depends on the noise model above.
- The shared "any state" signal is a network-wide reduction (a wired-OR), not a fully local rule. Quiet states can also be states the reach probability has not reached yet; local quietness does not guarantee global convergence ([Savari & Bertsekas 1996](https://www.mit.edu/~dimitrib/Savari_Bertsekas.pdf)). We give no guarantee; we only measured.
- The Follow-up 3 rule's main weakness (about one fifth of problems never stop) was diagnosed above. It was not repaired; it was replaced.
- The comparison is between stopping rules on one network. Other planners (RTDP, LRTDP, MCTS) were not run. Statistics: 30 problems per map, one network seed per problem, 6 development and 3 held-out maps per size. Problems from the same map share its layout, so the 270 held-out problems are not 270 independent environments; the map-to-map spread is only seen through 3 maps per size. Everything is a CPU simulation, where value iteration (median 67–160 sweeps) is much faster.

**Formulas** (code: `run_problem` and `Net` in `code/followup4/s12.py`; the network update itself is identical to `settle_adapt` in `code/followup3/s11.py`, checked by matching stop steps and policies)

Symbols (in addition to those of Follow-up 3):

| symbol | meaning |
|---|---|
| $m_t(s)$ | running estimate of the discounted reach probability (leaky average, length $n_{s,t}$) |
| $h_t(s)$ | second leaky average of the same input, length $\max(n_{s,t}/2,1)$ |
| $\bar x_t(s)$ | replica average of the binary p-bits at step $t$ |
| $s_0$ | start state; $\mathcal S$ = non-goal states |
| $\tau_0=20$ | window (the initial averaging length) |
| $\sigma_t(s)$ | $\sqrt{m_t(s)(1-m_t(s))/K}$, the per-step standard deviation of $\bar x$ under independent replicas |
| $\ell_t(s)$ | estimated remaining lag of $m_t(s)$ after subtracting the expected noise |
| $n_{s,t}$ | averaging length used for the current update (it is reset to 20 after a jump, after $m$ and $h$ are updated) |

Value change (`value_ε`):

$$
\max_{s\in\mathcal S}\big|m_t(s)-m_{t-\tau_0}(s)\big|<\varepsilon\,\frac{1-\gamma}{2\gamma}\,m_t(s_0)
$$

In code, $m_t(s_0)$ is floored at $10^{-9}$. For exact value iteration, a max-norm change below $\varepsilon(1-\gamma)/(2\gamma)$ guarantees an $\varepsilon$-optimal greedy policy (Puterman 1994). Here it is applied to a noisy running estimate over a window, so that guarantee does not carry over; it is used as a heuristic.

Per-state settling (`local_ε`):

$$
\forall s\in\mathcal S:\quad \big|m_t(s)-m_{t-\tau_0}(s)\big|\le\varepsilon\,\frac{1-\gamma}{2\gamma}\,m_t(s)
$$

Accuracy target (`target2_δ`):

$$
\ell_t(s)=2\,\max\!\Big(\big|h_t(s)-m_t(s)\big|-\sqrt{\tfrac{2}{\pi}}\,\frac{\sigma_t(s)}{\sqrt{6\,n_{s,t}}},\;0\Big),\qquad
\forall s\in\mathcal S:\quad \ell_t(s)+\frac{\sigma_t(s)}{\sqrt{2\,n_{s,t}}}\le\delta\,m_t(s)
$$

For an input with a linear trend, leaky averages of lengths $n$ and $n/2$ lag by about $n$ and $n/2$ times the slope, so the lag of $m$ is about $2(h-m)$. For independent input noise of variance $\sigma^2$, the difference of the two averages has variance about $\sigma^2/(6n)$ (its expected absolute value, $\sqrt{2/\pi}$ times its standard deviation, is subtracted), and $m$ itself has variance about $\sigma^2/(2n)$. These are steady-state approximations for a fixed averaging length ($1/n\ll1$) and independent input noise; the adaptive averaging length and the correlated network dynamics violate them to some extent. Because $\sigma_t(s)\propto\sqrt{m_t(s)}$ for small $m$, a relative criterion is hardest to meet at states with a small reach probability; this may contribute to the non-stopping at small $\delta$ (we did not measure which states blocked the stop). The rule is checked from step $2\tau_0$ on.

Split R-hat (`rhat_θ`): $M=4$ networks with different seeds; $\bar x$ recorded every 5 steps; the first half discarded; split $\hat R$ without rank normalization ([Vehtari et al. 2021](https://sites.stat.columbia.edu/gelman/research/published/Vehtari_etal_2020_rhat_ess.pdf)) at every non-goal state, checked every 20 steps; cost is $4t$.

Patience and collapsing bound: with $q_t$ = steps since the last meaningful policy change (Follow-up 3 definition) and the Follow-up 3 agreement test passing, stop when $q_t\ge\max(L,2\tau_0)$ (patience) or $q_t\ge\max\big(L^2/(L+t),\,2\tau_0\big)$ (collapsing bound), with $L=P\tau_0$.

Measures: exact success $=\Pr[\text{reach }G\text{ within }H\mid\pi]$ computed by $H$ backward sweeps on the true table (`exact_success`); recorded every 20 steps for $t_{\text{reach}}$; "too early" = success below value iteration − 0.01 at the stop.

Borrowed: the value-iteration stopping test (Puterman 1994), split R-hat (Gelman et al.; Vehtari et al. 2021), patience in early stopping, collapsing decision bounds from sequential-sampling models (Drugowitsch et al. 2012), the trend estimate from two exponential averages (double exponential smoothing; Holt 1957, reprinted in Int. J. Forecasting 20(1):5–10, 2004, [RePEc](https://econpapers.repec.org/RePEc:eee:intfor:v:20:y:2004:i:1:p:5-10)), the a-posteriori contraction bound (tried and dropped). Our own: evaluating all rules on one shared trajectory with exact success, the per-state form with each state's own value as the scale, and the accuracy-target rule with the noise subtraction.

**Related work**: stopping asynchronous iterations, where local quietness does not imply global termination ([Savari & Bertsekas 1996](https://www.mit.edu/~dimitrib/Savari_Bertsekas.pdf)); local stopping of consensus algorithms, where each node counts consecutive agreements with its neighbours and stops after the network diameter (Xie, You & Wu, "How to Stop Consensus Algorithms, Locally?", [arXiv:1703.05106](https://arxiv.org/abs/1703.05106); deterministic, known diameter); termination detection in distributed computing (Dijkstra, [EWD687a](https://www.cs.utexas.edu/users/EWD/transcriptions/EWD06xx/EWD687a.html)); MCMC convergence diagnostics ([Vehtari et al. 2021](https://sites.stat.columbia.edu/gelman/research/published/Vehtari_etal_2020_rhat_ess.pdf); review [Roy 2019](https://arxiv.org/abs/1909.11827)); collapsing decision bounds ([Drugowitsch et al. 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3329788); [Tajima et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4992126)); Labeled RTDP, which marks a state solved once the Bellman residuals of it and the states reachable from it under the greedy policy are small ([Bonet & Geffner 2003](https://aaai.org/papers/icaps-03-002-labeled-rtdp-improving-the-convergence-of-real-time-dynamic-programming/)); it updates states reached by simulation and labels them, whereas our rules watch the running estimates of all non-goal states and use no Bellman residual. We did not run RTDP or LRTDP. The large p-bit machine experiments we read report runs with preset numbers of sweeps or preset schedules (for example, one million p-bits, [arXiv:2606.25313](https://arxiv.org/abs/2606.25313)). In the literature we reviewed, we did not find a stopping rule of this kind evaluated inside a stochastic binary network for planning. This is a limited literature observation, not a claim of priority.

**Hand-set numbers in this follow-up**: cap 4,096 steps (the plan said 8,000; lowered after the pilot for run time); fixed budgets 64–4,096 doubling; $\varepsilon$ 0.3, 0.1, 0.03, 0.01 (relative, not absolute); R-hat 1.1, 1.05, 1.01 with $M=4$, thinning 5; $P$ = 2–64; window $\tau_0=20$ (the Follow-up 3 initial averaging length); success tolerance 0.01; success recorded every 20 steps; 30 problems per map. For the new rules: $\varepsilon=0.3$ (chosen after Experiment 1), $\delta=0.1, 0.05, 0.03$ (targets), half averaging length for $h$, and the criterion lines 90%, 95%, 2% and 0.5 points (fixed before the held-out run). Everything else is the Follow-up 3 network. There are no word lists or lists of answers.

**Reproduce** (CPU, NumPy only):

```bash
cd code/followup4
OMP_NUM_THREADS=1 python s12.py --size 16 --rooms 7 --nq 30 --out /tmp/fu4 \
  --set '{"M":1,"rhat":[],"patience":[],"local_eps":[0.3],"target2":[0.1,0.05],"eps":[0.3]}'
# held-out map 7, 16x16: about 7 minutes on one core; per-problem files match results/followup4/s15_heldout/n16_r7/
python decide_s15.py      # Experiment 4 table and criteria from the saved results
python decide_s12.py      # Experiment 1 criteria;  python summarize_s12.py <dir>  for the full tables
python target_check.py ../../results/followup4/s14_target   # Experiment 3
bash run_main.sh; bash run_s13.sh; bash run_s14.sh; bash run_s15.sh   # full runs (hours; resume per problem)
```

Colab (no Google Drive needed; quick check, the held-out maps and optional maps 1–6, results printed in the notebook): [https://colab.research.google.com/drive/1_9CE3yMXHEzcDMhuOYjcfcqyTsJ0cs5a](https://colab.research.google.com/drive/1_9CE3yMXHEzcDMhuOYjcfcqyTsJ0cs5a) (`colab/followup4_colab.ipynb`, built by `colab/build_nb_followup4.py`).

Code `code/followup4/` (`s12.py` the network stepped one tick at a time and all stopping rules, `run_*.sh` the runs, `summarize_s12.py`, `decide_s12.py`, `decide_s15.py`, `target_check.py`, `diag_nonstop.py`, `make_figures_fu4.py`), results `results/followup4/` (`s12_compare` Experiment 1, `s12_nonstop_diagnosis`, `s13_local` Experiment 2, `s14_target` Experiment 3, `s15_heldout` Experiment 4; one JSON per problem plus `summary.txt`), logs `logs/followup4/`, plans `plans/PLAN_S12.md` and `plans/PLAN_S15_heldout_rooms7-9.md` (Japanese working notes; they use informal words for the same quantities). In the code and result files the Follow-up 3 rule is named `ours`, per-state settling `local_ε`, the accuracy target `target2_δ`, and the value-change test `value_ε`; `walk` refers to the forward rollouts and `room` means map.

## Follow-up 5: planning while acting in a maze that changes, and a stopping rule based on the estimated remaining drift (2026-12-09 to 12-11)

**Main result.** The network of Follow-ups 3–4 was kept running while the agent moved (one network run per agent step, warm-started from the previous step, with a per-step deadline), in 16×16 wind mazes that change partway through an episode.
- **Warm start.** In the first stage, the median ratio of updates spent while moving (warm start / restart from scratch) was 0.02–0.67, depending on the kind of change, the settings and the deadline. With the pre-start warm-up included, the total was about twice that of restarting from scratch at the same deadline, and the action regret was 1/2–1/7 of it.
- **Pre-specified criteria.** The two criteria evaluated in the first stage were not met: the goal-rate line, and "the best setting differs by kind of change".
- **Diagnosis.** Most remaining errors before the change were at states the per-state stopping test had already declared settled. Their running averages were still drifting slowly.
- **New stopping rule.** A new per-state rule stops when the estimated remaining drift plus noise of each running average is at most $\delta=5\%$ of its value.
  - On three maps not used while designing the rule (maps 4–6) it cut the error before the change to about 1/3 (0.34–0.38) of the old rule, at about 2–2.8 times the update steps (warm-up included). The error is measured on the agent's own model; the true-world regret was about the same for all rules.
  - Against the old rule with a tighter $\varepsilon=0.1$ it used 0.69–0.97 times the updates, and its error was slightly higher (1.04–1.33 times per map).
  - Its warm-up stopped by itself before the cap in all 18 problems at 24×24 and at 32×32 (with 0 of 18 failures, a one-sided 95% upper bound of 15% on the failure rate if the problems are independent; this ignores clustering by map), and in 17 of 18 at 16×16 in Experiment 4. The warm-up grew only 1.32× from 16×16 to 32×32 on these maps.
  - On an error–cost curve with three values of each knob, it was below the $\varepsilon$ curve at 24×24 (0.46–0.77× the error at equal cost) and on it at 16×16. The pre-specified criterion required both sizes, so it is not met.
- **Other parts.** Reading the action from the values, and spending saved updates on steps where the model changed, reduced errors right after a blocked passage.
- **Scope.** Everything is a CPU simulation on three maps per experiment. No speed or energy advantage is claimed, and no standard planner (LRTDP, prioritized sweeping) was run.

### Setting

In this section $n$ is the side length of the map (16, 24 or 32); a state's averaging length is written $n_t$.

**Environment.** The Windy Gridworld-style maps of Follow-ups 3–4 at 16×16 ($\gamma=1-1/(2n)$, $K=n$ replicas, the same network update and the same learned wind model). A problem is a start and a goal whose first shortest path $P_0$ (4-neighbour, wind ignored) has length $L\ge n$. The world changes at agent step $\lceil L/3\rceil$. The place is the cell $c$ two thirds along $P_0$ (index $\mathrm{round}(2L/3)$ from the start). Place and time are the same for every agent. Four kinds of change:
- **block:** a 3×3 block of rock centred at $c$. It is visible once it enters the agent's 5×5 view.
- **gust:** a band 3 cells wide through $c$, across $P_0$ and from wall to wall, set to the strongest wind level. It is not visible.
- **drift:** from the change on, $k=\max(1,\mathrm{round}(|S|/2n))$ random cells per step move one wind level up or down. It is not visible.
- **none:** a control.

The step limit is $H=\lceil1.5L'\rceil+2$, with $L'$ the shortest path after the change.

**The agent's model.**
- Rocks are updated from the view.
- Wind is a per-cell belief over levels, starting from the true map. The task is therefore adaptation to changes from a known initial map, not learning the map. It is updated from where the agent was carried, using a filter with a change probability.
  - The posterior probability that the cell changed is $q=hL_u/(hL_u+(1-h)L_b)$, where $L_b$ and $L_u$ are the likelihoods of the observed landing under the current belief and under a uniform prior.
  - The new belief is the $q$-weighted mixture of the two posteriors.
  - This is the form of the Bayes Factor Surprise of [Liakoni et al. 2021](https://arxiv.org/abs/1907.02936) (Neural Computation 33(2)); we did not derive it independently.
  - The change rate $h$ is one number shared by all cells: $h=(\sum q+1)/(N_{\text{obs}}+|S|+2)$, where the sum and $N_{\text{obs}}$ run over all landings observed so far. Counting each cell of the given map as one unchanged observation gives $h_0=1/(|S|+2)$.
- Table rows whose belief changed are replaced every step.
- A state's averaging is reset (its averaging length goes back to $\tau_0=20$) only when $q>1/2$ at that cell or a new rock is seen. In the rest of this section this is called a reset event.

**One agent step.**
1. Observe, then update the tables.
2. Run the network one update at a time until its stopping rule fires or the deadline $D$ (at least 1 update).
3. Take the greedy action in the true world.

Before the first step, a warm-up runs the network over all states and without urgency until its stopping rule fires (cap 4,096). The warm-up is shared by all warm-started agents of a problem.

**Stopping rule of the network (Follow-up 5, first part).** Each state applies the per-state settling test of Follow-up 4 ($\varepsilon=0.3$, window $\tau_0$). A state that fails it sends a "still changing" time stamp upstream along the read-out action, one hop per update, the same speed as the values themselves. A state counts as settled $\tau_0$ updates after the newest stamp reached it. This is inspired by termination detection in diffusing computations ([Dijkstra & Scholten 1980](https://www.cs.utexas.edu/users/EWD/transcriptions/EWD06xx/EWD687a.html)) but is not that algorithm, and a settled network is not a proof that every value has converged. The network stops when every checked state is settled.

**Three settings, all 8 combinations.**
- **A (warm start):** keep the whole network state between steps (otherwise start from scratch every step).
- **B (check only visited states):** check only states whose visit count in the forward rollouts from the current position is at least 0.05 of the largest count (the Follow-up 3 threshold).
- **C (urgency):** at the $t$-th update of a step, multiply the threshold by $D/\max(D-t,1)$.

Each combination was run with $D=2n, 8n, 32n$.

**Baselines.**
- Fixed number of updates per step ($b=1n\ldots32n$), with and without warm start.
- Value iteration on the agent's own model every step ("model VI").
- Value iteration on the true world ("true VI", a reference, not a bound on what an agent without the information can reach).

**Measures.**
- Action regret $Q^*(s,a^*)-Q^*(s,a)$ per step, in the true world and in the agent's model.
- Goal rate.
- Network updates.
- Detection delay.
- False resets on the no-change scenario.

**Criteria written before the run** (`plans/PLAN_S16.md`, Japanese). The unit is the problem, with map-clustered bootstrap intervals.
- (Main 1) Warm start pays if all three hold, in 5 of 6 (kind × size) groups:
  - the median update ratio (on/off) is ≤ 0.5;
  - the one-sided 95% upper bound of the regret difference is ≤ +0.002;
  - the one-sided 95% lower bound of the goal-rate difference is > −5 points.
- (Main 3) The best setting differs by kind of change. The best setting is the cheapest one within $\max(0.1L_{\min},0.0005)$ of the lowest regret. "Differs" also requires that the differences between the chosen settings have intervals that exclude 0.
- (Main 2, Main 4) were planned for held-out maps 7–9 and a run-time switching variant. They were not run, because the study changed direction after the analysis below.

### Experiment 1: first stage (16×16, maps 1–3, 6 problems × 4 kinds × 2 repeats, 38 agents, 5,472 episodes)

(`results/followup5/s16_stage1.tar.gz`. A second stage toward the planned size was started and stopped by us after about 14,500 episodes, for analysis. It is kept as `s16_stage2_partial.tar.gz` and not used for any criterion.)

Updates per episode, excluding the warm-up, for the warm-started network with B and C on and $D=2n$: none 140, drift 136, gust 243, block 381. The smallest fixed budget (16 updates per step) used about 320–350.

On block, the network with warm start and $D=8n$ had regret 0.0003 with 1,135 updates. A fixed 128 updates per step had 0.0004 with 2,556, and a fixed 512 had 0.0002 with 9,913. These counts exclude the warm-up. With the warm-up included, see the corrected measures below.

- **Main 1 was not met.** The update ratio was 0.02–0.67 (≤ 0.5 in 32 of 36 comparisons) and every regret upper bound was ≤ +0.0007. The goal-rate lower bounds were −3 to −25 points. Goal rate depends on how the wind lands the agent, and with 18 problems × 2 repeats the interval was too wide for this line.
- **Main 3 was not met.** The same setting (A, B, C on, $D=2n$) was chosen for all three kinds; 14–16 settings were within the tolerance.
- Detection: block 90% (median 2 steps), gust about 50% (median 4), drift 64 of 1,368 episodes. There were 33 false resets on the no-change scenario over 1,368 episodes.
- Without warm start and with the smallest fixed budget, the goal rate fell to 44–72%.

**Corrections to the measures after an external review** (ChatGPT and Gemini, then checked by us; not used for any criterion):
- The goal-rate ceiling we first reported (about 80%) was a per-step average, not the probability from the start. Recomputed as the exact probability of reaching the goal from the start with the start policy held fixed (144 runs): true VI 0.877, model VI 0.878, warm-started network 0.875 in every setting, without warm start 0.81–0.86.
- The update counts had left out the warm-up (median 1,201 updates).
  - With it included, the warm-started network at $D=2n$ used 1,433–1,688 updates per episode. That is about twice the no-warm-start network at the same deadline (667–705), with 1/2–1/7 of its regret.
  - Against the no-warm-start network with about the same regret ($D=8n$, about 2,700) it used 0.55–0.9 times as many.
  - On episodes of about 25 steps the warm-up is not paid back by the savings while moving.
- Most of the true-world regret on gust is not knowing the change. Model VI on the agent's own tables had 0.00052, the network 0.00057–0.00062.

### Diagnosis: where the remaining errors are

**What the network misses** (`results/followup5/s16_miss_diagnosis.tar.gz`, maps 1–3, 4 problems × 2 repeats × 4 kinds × 12 warm-started settings, 1,152 episodes; exploratory, no pre-set criterion). At every step we split the need-weighted model regret by where the error sits at the moment the network stops. The weight is the expected visits under the exact model policy over the remaining steps, times the regret of the network's action at that state. Results:
- Before the change, 80–100% of the error was at states already declared settled. The network stopped by its own rule in 90–100% of steps, so a longer deadline did not help.
- States the "still changing" signal missed because it follows only the read-out action: 0–3% of the error.
- States outside the checked set (B): 10–15%.
- At the step where a block is seen, almost all error was at states not yet settled when the deadline cut the run.
- With $\varepsilon=0.1$ instead of 0.3, the error before the change fell to about 1/4, with about 7 times the updates per step.

**Releasing a stopped network** (`results/followup5/s17_release_test.tar.gz`, 96 episodes, 655 stop points). A copy of the stopped network was run on for $+n$, $+4n$ and $+16n$ updates without stopping:
- Before the change, $+16n$ (256 updates, more than ten times a normal step) removed only 20–40% of the error.
- At the step where a block is seen, $+16n$ removed 92% (network with $D=2n$).
- Reading the action from the values, $\arg\max_a\sum_jP(j\mid s,a)m(j)$, instead of from the action counts, removed 63% at that step with no extra updates.

**Cause, from independent branches** (`code/followup5/s17_branch.py`, 16 branches with different random numbers from the same stopped network). After +1,024 updates, 80–90% of states moved in the same direction in every branch (movement ÷ branch spread 8–17), with a median size of 0.5–1.7% of $m$. The running averages (length up to 2,000) were still drifting slowly toward their limit. The old test, which looks at the change over 20 updates, reads that drift as settled.

### Experiment 2: stopping on the estimated remaining drift (16×16, maps 4–6)

The plan (`plans/PLAN_S17_stop.md`, Japanese) went through three review rounds by ChatGPT and Gemini before the run. Two claims of the reviewers were withdrawn after we asked back, and both are kept in the plan's review notes:
- that $\sigma/\sqrt{6n_t}$ is the wrong steady-state noise of the difference of the two averages (it is right at a fixed averaging length);
- a citation of IDBD as a stopping rule (it is a step-size adaptation method).

**Rule.** Each state keeps two leaky averages of the same input: $m$ with coefficient $1/n_t$ and $m_s$ with $1/\max(n_t/2,1)$. For an input that still drifts linearly, $m_s$ leads and the lag of $m$ is $(m_s-m)\,G_m/(G_m-G_s)$; this is the trend estimate of double exponential smoothing (Brown 1959; Holt 1957). We added three corrections:
- The variances of $m$, $m_s$ and their difference are followed through the coefficients actually used. A fixed-length formula was 1.5–3.8 times too small while $n_t$ grows.
- The lag factor $G_m/(G_m-G_s)$ is followed the same way. It is about 3 while $n_t$ grows and 2 at a fixed length; with a fixed factor of 2 the rule captured only 2/3 of the lag.
- The noise is inflated by $(1+\rho)/(1-\rho)$, with a lag-1 correlation proxy $\hat\rho$ that each state reads from its own input (not the conventional sample autocorrelation; checked only by the calibration below). Inside the network the noise was 1.2–1.7 times the independent-input value; the estimate read 1.44–1.54.

A state is settled when the estimated remaining drift plus noise is at most $\delta\,m$, with $\delta=0.05$ as fixed on static maps in Follow-up 4. The "still changing" signal, the checked set and the urgency stay as before.

This quantity is an estimate of the remaining movement under a locally linear trend, not a bound on the error. Calibration on synthetic series uses exactly the network's code path (`code/followup5/s17_calib.py`, 4,000 series of 4,000 updates per condition, $K=16$, input mean 0.2–0.45; `results/followup5/summary_s17_calib_v2.txt`). "Within" means $|m-p_t|\le e$, where $p_t$ is the present input mean.
- **Independent input:** within 77–83% of the time; the predicted noise of $m$ matched the measured one within 5%.
- **Correlated input** ($\rho=0.5$): $\hat\rho$ read 0.48–0.50, within 77–82% (67–70% without the inflation). The inflated noise SD of the difference $m_s-m$ was 0.9–1.5 times the measured one (1.4–1.5 in the first 300 updates; at $\rho=0.9$, 1.1–1.2 after 300 updates and 1.7 at update 100): the difference of two averages passes less of the slow, correlated part, so there the rule subtracts somewhat too much noise from the drift term.
- **Strongly correlated input** ($\rho=0.9$): the noise SD of $m$ itself was under-predicted by about 30% (within 60–63%), but only 0–3% of states settled.
- **Anti-correlated input:** $\hat\rho$ is clipped at 0, so the noise is over-predicted (within 85–90%).
- **Linear drift and a drift that reverses:** within only 37–44% during the drift, but the share of series that were settled ($e\le\delta m$) while $|m-p_t|>\delta p_t$ was 0–8% at each check point after update 300 (the denominator is all series at that point, settled or not). Right after a reversal it rose to 16%, and at update 300 of a reversing series it was 27%.
- **A step in the input:** 20 updates after the step, 94–95% of states were wrongly settled. The jump test of the averages resets them only after about 40–100 updates, so wrong stops in that interval remain a failure mode. Inside the network the "still changing" signal and reset events can help, but only once the change is detected (block 90%, gust about 50%, drift rarely; Experiment 1).

The first version of this calibration (before the review) checked an earlier form without the correlation factor and with a variance floor; that is why the earlier text gave a single 77%.

**Variants.**
1. Old rule ($\varepsilon=0.3$), action from counts.
2. Old rule, action from values.
3. New rule, counts.
4. New rule, values.
5. Rule 4 plus a carry-over of unused updates: unused updates on quiet steps are saved, and a step with a reset event may use $D$ plus the savings.
6. $\varepsilon=0.1$, values.
7. Fixed $2n$ and $8n$ updates per step.
8. Model VI and true VI.

All variants were run with B and C both on and both off, and $D=2n, 8n$. Each variant's warm-up used its own stopping rule and is counted. Variants that differ only in the read-out share one warm-up (run with the count read-out), so a read-out comparison starts from the same network state and differs only after the start. It measures the effect of the read-out after a common warm-up, not of using the value read-out during the warm-up as well.

**Main measure.** The need-weighted model regret of the read-out action over all states (weights: expected visits of the exact model policy from the current state over the remaining steps). It is split into before the change, the reset step, and the 3 steps after. The other measures are the update steps including the warm-up, the Bellman residual, and the share of steps cut by the deadline.

**Run.** Maps 1–3 were used once, to fix the floor that excludes problems with negligible baseline error. The floor is 1/10 of the median error of rule 1, $9.5\times10^{-5}$, fixed before maps 4–6 were run. The main run used maps 4–6, 12 problems × 2 repeats × 4 kinds × 28 agents: 8,064 episodes (`results/followup5/s17_main.tar.gz`).

| criterion (written before the run) | result | |
|---|---|---|
| error before the change, 3/1 and 4/2, ≤ 0.5 in ≥ 3 of 4 kinds | 0.34–0.38 in all kinds and settings | met |
| updates (with warm-up), 3 vs 6 ($\varepsilon=0.1$), fewer in ≥ 3 of 4 kinds | 0.69–0.97 times | met; the error was slightly higher than 6 (per map 1.04, 1.33, 1.16 times) |
| read-out at the block reset step, 2/1 and 4/3, lower | 0.64–0.80 and 0.68–0.88 | met |
| carry-over at the block reset step, 5/4, lower | 0.16–0.22 | met |
| carry-over, steps +1 to +3, not worse | 0.31–0.92 | met |
| carry-over, total updates, 5 ≤ 4 | 1.05–1.17 times | not met |
| steps cut by the deadline ≤ 5% (3, 4, 5) | $D=8n$: 0–3.5%; $D=2n$ on block: 35–46% | partly not met |

- The ratios are means over the 72 (problem, repeat) pairs of each kind (36 problems on 3 maps), paired by problem; the per-map values move in the same direction (the new rule had less error than the old one in 87%, 100% and 95% of problems on maps 4, 5 and 6). No map-level intervals are given, and 3 maps cannot show the spread between maps.
- "Steps cut by the deadline" counts only steps that reached $D$. With urgency (C) on, some steps stop because the relaxed threshold is met; these were not logged separately.
- Most of the gain came from a longer warm-up: a median of 1,245 updates with the old rule and 3,471 with the new one. After the start, with no change, the network used about 1–4 updates per step.
- The Bellman residual roughly halved (0.0037 → 0.0017), the same as $\varepsilon=0.1$.
- On block, rule 5 with $D=8n$ had an error of 0.00062 at the reset step with 5,120 updates per episode. A fixed $8n$ per step had 0.0020 with 6,328.
- The true-world regret was about the same for all variants. On gust and drift it is dominated by not knowing the change.

### Experiment 3: across sizes (maps 4–6, no change and block, $D=8n$, B and C on)

The warm-up cap was scaled with the area: 4,096, 9,216 and 16,384. A first check used 2 problems per map. The second used 6 problems per map, with criteria written before the run (`plans/plan_size2.md`). It added a comparison that keeps the $\varepsilon=0.1$ threshold at its 16×16 value ("$\varepsilon=0.1$ fixed"), because the plain threshold $\varepsilon(1-\gamma)/(2\gamma)$ gets stricter as $\gamma$ grows with the map. The first and second checks share the problems they have in common (`results/followup5/s17_size_and_curve.tar.gz`, 504 new episodes).

| criterion | result | |
|---|---|---|
| 1. warm-up median at 32×32 ≤ 2 × 16×16 | 4,632 / 3,498 = 1.32 | met |
| 2. vs $\varepsilon=0.1$ and vs $\varepsilon=0.1$ fixed, at 24 and at 32: error ≤ 1.25× and updates ≤ 1.0× | 24: 1.78/0.39 and 1.35/0.69; 32: 1.34/0.22 and 0.94/0.63 | 1 of 4, not met |
| 3. at 32×32, stops by itself in ≥ 90% and deadline cuts ≤ 5% | 100%, 0% | met |
| 4. at 32×32 block, reset-step error with carry-over ≤ old rule | 0.00081 / 0.00268 = 0.30 (the 8 of 18 problems in which both agents reached a reset step) | met |

- $\varepsilon=0.1$ never stopped before the cap at 24×24 and 32×32.
- $\varepsilon=0.1$ fixed hit the cap in 28% of problems at 24×24 and 11% at 32×32. At 16×16 it already hit the cap in half of the problems.
- The new rule used 22–69% of their updates and its warm-up stopped in every problem (18 per size). Its error was usually higher than theirs.
- The maps at 24×24 and 32×32 come from the same generator with the same seeds 4–6 (the layouts differ with size), the seeds whose 16×16 maps were used in Experiment 2. This is a test across sizes within one map family, not a separate replication.

### Experiment 4: error–cost curves (16×16 and 24×24, maps 4–6, 6 problems, no change)

To compare the rules without picking one value of each knob, both knobs were stepped: $\varepsilon=0.3, 0.1, 0.03$ and $\delta=5\%, 2.5\%, 1.25\%$. Criterion, written before the run (`plans/plan_curve.md`): at each size, the $\varepsilon$ points are joined linearly in log cost. The $\delta$ curve is "below" if at least 2 of its 3 points have at most 0.9 times the $\varepsilon$ curve's error at the same cost. "About equal" is 0.9–1.1 and "above" is more than 1.1 at 2 or more points. The criterion is met if "below" holds at both sizes.

| | 16×16 updates / error (share at cap) | 24×24 |
|---|---|---|
| $\varepsilon=0.3$ | 1,314 / 0.00230 (0) | 2,843 / 0.00115 (0) |
| $\varepsilon=0.1$ | 3,948 / 0.00062 (0.50) | 12,669 / 0.00024 (1.00) |
| $\varepsilon=0.03$ | 6,408 / 0.00055 (1.00) | 14,529 / 0.00025 (1.00) |
| $\delta=5\%$ | 3,568 / 0.00068 (0.06) | 4,482 / 0.00049 (0) |
| $\delta=2.5\%$ | 5,038 / 0.00059 (1.00) | 6,014 / 0.00032 (0) |
| $\delta=1.25\%$ | 5,943 / 0.00056 (1.00) | 10,415 / 0.00028 (0.72) |

- At 24×24 the $\delta$ curve was below at all three points (0.56, 0.46 and 0.77 times for $\delta$ = 5%, 2.5% and 1.25%). $\varepsilon$ gave either an early stop (0.3) or a run to the cap (0.1 and below), with no measured point in between; the $\varepsilon$ curve there is a straight line between 2,843 and 12,669.
- At 16×16 the curves overlapped (0.89, 1.01, 1.00). Most settings hit the 4,096 cap and the error levelled off near 0.00055.
- **The criterion was not met**, since it required both sizes.

### What this shows and what it does not

- **Warm start.** A stochastic network that keeps running between agent steps spent few updates where nothing changed and more where its model changed: 3.6–9 times as many updates per step on steps with a reset event as on other steps (block 128 vs 36, gust 111 vs 12; maps 1–3). With the warm-up counted it was not cheaper than restarting on short episodes. Its regret was lower.
- **Where the old rule stops too early.** The per-state test of Follow-up 4 declared states settled while their long running averages were still drifting. A test of the remaining drift estimated from two averages of different lengths fixed most of this, at more updates.
- **No tuning across sizes.** The new rule's only knob, $\delta$, was set on static 16×16 maps before these experiments and was not changed. With it the warm-up stopped by itself in every problem at 24×24 and 32×32 and in 17 of 18 at 16×16, and its cost grew little with size. In these runs, a hand-chosen $\varepsilon$ either stopped too early or did not stop at the larger sizes.
- **Not better than $\varepsilon$ at equal cost overall.** At 16×16, where $\varepsilon$ had been chosen, the two curves were equal. At 24×24 the new rule was better at equal cost. The pre-specified curve criterion and the size-test criterion 2 were not met.
- **The other parts.** Reading the action from the values and carrying unused updates over to reset steps helped right after a blocked passage. The carry-over raised the total updates (1.05–1.17 times). With $D=2n$, 35–46% of block steps were still cut by the deadline.
- **What we do not claim.**
  - The parts are known (see below); we claim at most this combination in this setting.
  - Three maps per experiment, 6–12 problems per map; problems from one map share its layout. No held-out maps were run for Experiment 1.
  - No comparison with LRTDP, prioritized sweeping or other planners.
  - The error measure uses the agent's model; the true-world regret is about equal across variants.
  - Everything is a CPU simulation, where value iteration on the same tables is much faster. No speed or energy advantage is claimed.

### Formulas

Code: `episode`, `think`, `Belief` and `MoveNet` in `code/followup5/s16.py`; variants in `code/followup5/s17stop.py`. The network update is that of Follow-up 4 (`Net` in `code/followup4/s12.py`).

| symbol | meaning |
|---|---|
| $x_t(s)$ | replica average of the binary units at update $t$ (the input of the averages) |
| $m,\ m_s,\ m_f$ | leaky averages of $x$ with coefficients $a=1/n_t$, $b=1/\max(n_t/2,1)$, $f=1/\tau_0$ |
| $n_t$ | averaging length of the state: +1 per update up to 2,000, back to $\tau_0$ on a jump or a reset event |
| $\sigma_t^2$ | $m(1-m)/K$ with $m$ before this update, the per-update variance of $x$ under independent replicas |
| $W_m, W_s, C, W_f$ | variances of $m$, $m_s$, $m_f$ and the covariance of $m$, $m_s$ from noise alone |
| $G_m, G_s, G_f$ | lag of $m$, $m_s$, $m_f$ per unit of linear drift per update |
| $\hat\rho$ | lag-1 correlation proxy of $x$, read by the state from its input increments and the residual around $m$ |
| $\delta$ | requested relative accuracy (0.05) |

Remaining drift (`MoveNet.resid`):

$$
W_m\leftarrow(1-a)^2W_m+a^2\sigma_t^2,\quad W_s\leftarrow(1-b)^2W_s+b^2\sigma_t^2,\quad C\leftarrow(1-a)(1-b)C+ab\,\sigma_t^2,\quad W_f\leftarrow(1-f)^2W_f+f^2\sigma_t^2
$$

$$
G_m\leftarrow(1-a)(G_m+1),\qquad G_s\leftarrow(1-b)(G_s+1),\qquad G_f\leftarrow(1-f)(G_f+1)
$$

$$
\hat\rho=1-\frac{\overline{(x_t-x_{t-1})^2}}{2\,\overline{(x_t-m)^2}},\qquad r=\frac{1+\hat\rho}{1-\hat\rho}
$$

$$
e(s)=\frac{G_m}{G_m-G_s}\max\!\Big(|m_s-m|-\sqrt{\tfrac{2}{\pi}}\sqrt{r\,(W_m+W_s-2C)},\,0\Big)+\sqrt{r\,W_m},\qquad
\text{settled}\iff e(s)\le\delta\,m(s)
$$

- Order within one update: $W$, $C$ and $G$ are updated with the coefficients of this update, then the averages, then the jump test, then the two running means in $\hat\rho$ (coefficient $a$, around the updated $m$). $\hat\rho$ is clipped to $[0,1-10^{-9}]$.
- Start: $W_m=W_s=C=W_f=\sigma^2$ (the variance of one sample), $G_m=G_s=G_f=0$, $\overline{(x-m)^2}=\sigma^2$, $\overline{(x_t-x_{t-1})^2}=2\sigma^2$. There is no $x_{t-1}$ at the first update, so the two running means in $\hat\rho$ start changing from the second update.
- Jump (Follow-ups 3–4): $|m_f-m|>\sqrt{2\log(\max(n_t,2)|S|)}\;\mathrm{se}_f$ with $\mathrm{se}_f=\sqrt{(m_f(1-m_f)+1/(K\tau_0))/(K\tau_0)}$; then $m=m_s=m_f$ and $n_t=\tau_0$. A reset event sets $n_t=\tau_0$ without changing $m$. The two running means in $\hat\rho$ are not reset (the correlation is taken as a property of the network dynamics; not tested).
- Assumptions, in three layers: (1) $\sigma_t^2=m(1-m)/K$ is an estimate of the input variance under independent replicas; (2) given that, the recursions are exact for temporally independent input; (3) the factor $r$ is the long-average variance factor of a stationary AR(1) input, applied to the time-varying filters as an approximation.
- On a jump ($m=m_s=m_f$, $n_t=\tau_0$), $W_m=W_s=C=W_f$ and $G_m=G_s=G_f$, where $W_f$ and $G_f$ are followed with coefficient $f$.
- The second term subtracts the expected absolute difference due to noise alone, using the Gaussian approximation $E|Z|\approx\sqrt{2/\pi}\,\mathrm{SD}(Z)$. This is an approximation for the difference of the two averages, not an identity for the network input. $r$ is the variance factor of a long average of an AR(1) input.

Old per-state test (Follow-up 4): $|m_t(s)-m_{t-\tau_0}(s)|\le\varepsilon\frac{1-\gamma}{2\gamma}m_t(s)$. "$\varepsilon=0.1$ fixed" uses $\gamma=1-1/32$ in this threshold at every size.

Termination signal (`think`): a state failing its test sets its time stamp to $t$. Every update, each state takes the newest stamp of the successors of its read-out action, and is settled when $t$ minus the time the newest stamp arrived is at least $\tau_0$. With urgency (C) the threshold of the $u$-th update of a step is multiplied by $D/\max(D-u,1)$.

Read-out: counts $\arg\max_a \mathrm{cnt}(s,a)$ (Follow-up 3), or values $\arg\max_a\sum_jP(j\mid s,a)\,m(j)$ (`MoveNet.qread`).

Carry-over: savings start at 0 after the warm-up. A step with a reset event may run up to $D+$savings. After each step, savings $\leftarrow\max(\text{savings}+D-\text{used},0)$.

Change filter (`Belief.feel`): $q=\dfrac{hL_u}{hL_u+(1-h)L_b}$, $b'\propto(1-q)\,b\,\ell/L_b+q\,u\,\ell/L_u$, $h=(\sum q+1)/(N_{\text{obs}}+|S|+2)$. Here $\ell$ is the likelihood of the landing cell for each wind level, $u$ is uniform, and $L_b=b\cdot\ell$, $L_u=u\cdot\ell$.

Error measure: $\sum_s \nu(s)\,[\max_aQ_M(s,a)-Q_M(s,\pi(s))]$, where $Q_M$ is exact on the agent's tables and $\nu$ is the expected visits of the greedy $Q_M$ policy from the current state over the remaining steps.

**Borrowed and our own.**
- Borrowed:
  - the trend estimate from two exponential averages (Brown 1959; Holt 1957);
  - variance of an exponentially weighted average and the AR(1) variance factor (standard);
  - the change filter (Bayes Factor Surprise, Liakoni et al. 2021);
  - termination detection (Dijkstra & Scholten 1980);
  - the value-iteration stopping test (Puterman 1994);
  - warm-starting a sampler from the previous state (persistent contrastive divergence, [Tieleman 2008](https://icml.cc/imls/conferences/2008/papers/638.pdf); rejuvenation in sequential Monte Carlo, Gilks & Berzuini 2001);
  - spending computation where the model changed (prioritized sweeping, Moore & Atkeson 1993; [Mattar & Daw 2018](https://doi.org/10.1038/s41593-018-0232-z)).
- Our own:
  - following the variances, lag factor and correlation through the coefficients actually used by the network's adaptive averaging;
  - using the result as a per-state stopping test inside a running stochastic network;
  - the experimental design (changes at the same place and time for every agent, all setting combinations, the need-weighted error measure).

**Related work.**
- Interleaving planning and acting: anytime planning (Dean & Boddy 1988), Lin et al. 2015, Gu et al. 2021 on when to commit to an action, RTDP (Barto et al. 1995), [LRTDP](https://aaai.org/papers/icaps-03-002-labeled-rtdp-improving-the-convergence-of-real-time-dynamic-programming/) (Bonet & Geffner 2003, which also labels states as solved), [BRTDP](https://dev.icml.cc/Conferences/2005/proceedings/papers/072_BoundedRTDP_McMahanEtAl.pdf) (McMahan et al. 2005), RTAA*, D* Lite (Koenig & Likhachev 2002).
- Planning when the world changes: Pettet et al. 2024 ([arXiv:2401.01841](https://arxiv.org/abs/2401.01841)); NS-Gym ([arXiv:2501.09646](https://arxiv.org/abs/2501.09646)).
- Stopping rules for noisy iterations:
  - sign changes of successive increments as a stationarity signal (Kesten 1958, Annals of Mathematical Statistics 29(1)); a stationarity condition for SGD (Yaida 2019, ICLR);
  - stationarity tests for stochastic approximation (Pflug 1990; [Chee & Toulis 2018](https://proceedings.mlr.press/v84/chee18a.html));
  - MCMC convergence diagnostics (Geweke 1992; split R-hat, Vehtari et al. 2021);
  - stopping asynchronous iterations (Savari & Bertsekas 1996; Bertsekas & Tsitsiklis 1989).
- Sequential change detection, as alternatives to the change filter: CUSUM (Page 1954); Bayesian online change-point detection (Adams & MacKay 2007, [arXiv:0710.3742](https://arxiv.org/abs/0710.3742)).
- LRTDP labels a state solved when its Bellman residual, and that of the states its greedy policy can reach, is below a threshold. Our settled flag instead estimates the remaining movement of a noisy running average and passes a time stamp along the read-out action; it gives no guarantee.
- Value of computation: Russell & Wefald 1991.
- An Ising machine used for control at a fixed number of sweeps: Ising-MPPI ([arXiv:2512.15533](https://arxiv.org/abs/2512.15533)).
- Brain-inspired ideas that guided the design but are not claimed as models: Mattar & Daw 2018 (replay priority), Keramati et al. 2016, Redish 2016, Cisek and colleagues on urgency (Thura & Cisek 2014), Yu & Dayan 2005.

As far as we searched, we did not find this combination: a stochastic binary network that keeps running while the agent moves, with each state judging its own remaining drift. We did not find it compared across all setting combinations and kinds of change either. This is a limited search, not a priority claim.

**Hand-set numbers in this follow-up.**
- Course definition: change at step $\lceil L/3\rceil$, two thirds along $P_0$; 3×3 rock; band width 3; 5×5 view; drift $k$; $H=\lceil1.5L'\rceil+2$; $L\ge n$.
- Deadlines and budgets: $D=2n,8n,32n$ and fixed budgets $1n$–$32n$ (stepped to draw curves).
- Warm-up cap: 4,096 at 16×16, scaled by area.
- Kept from Follow-ups 3–4: $\varepsilon=0.3$, $\tau_0=20$, the visit threshold. $\delta=0.05$ was set on static maps in Follow-up 4 and kept fixed here.
- Reset line $q>1/2$: the more probable of "changed" and "not changed".
- Thresholds used only for judging results, never inside the network:
  - Experiment 1: 0.5, 0.002, 5 points, 5 of 6;
  - Experiment 2: 0.5, 3 of 4, 5%, and the floor (1/10 of the median error of rule 1);
  - Experiment 3: 2×, 1.25×, 1.0×, 90%, 5%;
  - Experiment 4: 0.9 and 1.1.
- There are no word lists or answer lists.

**Reproduce** (CPU, NumPy only; run from `code/followup5`):

```bash
# one problem of the main run (map 4, problem 1, repeat 0, no change), the 28 agents: about 4 minutes on one core
OMP_NUM_THREADS=1 python s17stop.py --size 16 --rooms 4 --qfrom 1 --nq 1 --reps 1 --kinds none \
  --agents cur_B,cur_q_B,res_B,res_q_B,res_qb_B,e01_q_B,clock,vi --out /tmp/fu5
# identical (update counts and per-step errors) to main/n16_r4/none/q1_rep0_*.json in results/followup5/s17_main.tar.gz; checked
python analyze17.py <dir>          # Experiment 2 tables and criteria
python analyze_size2.py <dir>      # Experiment 3;  python analyze_curve.py <dir>  for Experiment 4
python s16.py --rooms 1 --nq 6 --set '{"reps":2}' --out /tmp/s16   # Experiment 1 (all 38 agents; hours)
python analyze16.py <dir>          # Experiment 1 criteria
python s17_calib.py; python s17_branch.py        # synthetic calibration and the branch test
```

Tested with Python 3.13 and NumPy 2.5. Seeds are built from (size, map, problem, repeat, purpose, kind) in `s16.py`; the world and each network use separate random streams. In Experiments 2–4 the drift of the wind also has its own stream (`split_rng`); in Experiment 1 it shared the stream of the landings. The plans were kept as dated working notes during the work and are added to the repository with this follow-up, so their dates are not independently time-stamped by git (except `PLAN_S16.md`, committed earlier).

Colab (no Google Drive needed): [https://colab.research.google.com/drive/1a2OEHanmKJkQkK5wxZKHaH5h7gTnfQ9t](https://colab.research.google.com/drive/1a2OEHanmKJkQkK5wxZKHaH5h7gTnfQ9t) (`colab/followup5_colab.ipynb`, built by `colab/build_nb_followup5.py`).

**Files.**
- Code `code/followup5/`:
  - `s16.py`: environment changes, agent model, network loop, settings A/B/C, diagnostics.
  - `s17stop.py`: the stopping-rule variants.
  - `s17_calib.py` and `s17_branch.py`.
  - `analyze*.py`, and `run_*.sh` (resumable runners; output folder as the first argument).
- Results `results/followup5/`:
  - one tar.gz per experiment, one JSON per episode: `s16_stage1`, `s16_stage2_partial`, `s16_metrics_rerun` (the corrected measures), `s16_miss_diagnosis`, `s17_release_test`, `s17_shape` (maps 1–3, used only for the floor), `s17_main`, `s17_size_and_curve`;
  - `summary_*` with the tables above (files ending in `_ja.md` are Japanese notes);
  - `calib.json` and `branch.json`.
- Plans `plans/PLAN_S16.md`, `plans/PLAN_S17_stop.md`, `plans/plan_size2.md` and `plans/plan_curve.md`. These are Japanese working notes and use informal words for the same quantities.

## Follow-up 6: stopping computation when a regret proxy computed from the network's own time averages stabilizes (2026-12-17 to 12-19)

**Main result**: In the plan-while-acting setting of Follow-up 5, we studied the re-planning after a blocked passage. The stopping rule computes a proxy for the regret of the current action choice from the network's time averages (values, their noise, rollout occupancy) and stops when that estimate has stopped moving over a window of $\tau_0$ updates. It is a heuristic that detects stabilization of the estimate; it does not guarantee that the regret is small or that the values have converged. The rule (ELed) was selected after seeing the results of the earlier experiment s20; we then fixed it as the primary method before the run and tested it on 12 held-out 16×16 maps and 12 held-out 24×24 maps (experiment s22).

The rule updates every state at every tick; it does not change which states are computed. The attempts to allocate computation per state (s18, s19) either failed their pre-set criteria or drew their gain from the occupancy factor alone (see the development history below).
- Relative to the Follow-up 5 rule (S17, $\delta=2.5\%$) and within the pre-set non-inferiority margin, the p-bit updates after the change were 0.34× at 16×16 and 0.27× at 24×24. Both rules update every state at every tick, so ticks (time, if all states update in parallel) fell by the same ratio.
  - The one-sided 95% upper bounds of the update ratio were 0.37 and 0.29. The upper bounds of the regret difference were +0.00008 and +0.00015, inside the pre-set absolute margin of 0.0005.
  - **About the margin**: 0.0005 is a difference in mean per-step regret measured in discounted goal-reaching return (0.05 percentage points on that scale) and was fixed before s20. It is larger than S17's own regret (0.00043 and 0.00015), so in relative terms it is lenient. The regret ratio ELed/S17 was 0.95 at 16×16 (one-sided 95% upper bound 1.18) and 1.22 at 24×24 (upper bound 2.11); at 24×24 a relative worsening of up to about 2× is not ruled out (one map of 12, map 175, accounts for most of the excess: its regret difference was +0.00069). This relative-ratio analysis was added after the primary analysis, in response to review; it is descriptive and was not part of the pre-specified decision rule.
  - ELed had the higher regret on 6 of 12 and 5 of 12 maps; we found no directional consistency in the map-level comparisons. The per-map differences are in `results/followup6/s22_main_ja.md`.
- In s20 (the exploratory experiment in which the rule was selected) and s21 (additional held-out maps, where it ran as a secondary comparator, not the primary method), the same rule gave 0.24–0.33× the updates with the upper bound of the regret difference inside the margin. The only pre-specified confirmatory test is the one set of s22.
- The rule uses no per-state threshold $\delta$ and no occupancy cut-off for the set of states it checks.
- **Limits**:
  - With no change, or with a weak change that leaves the best action the same, it does not save updates (0.89–1.16× S17). On the no-change and weak-change scenarios, the Follow-up 5 rule with $\delta$ loosened to 5% reaches a similar regret with 0.06–0.25× the updates of S17 at $\delta=2.5\%$, far ahead of ELed (on the blocked passage it is the other way round: S17 at 5% used 0.87–0.88×).
  - CPU time fell on the blocked passage (0.79× and 0.51×), but the stopping computation itself is heavier than the sampling, and with no change the CPU time rises.
  - The simplest form with parts removed (the pre-specified primary method of s21) failed the pre-set criterion at 16×16.
  - Everything is a CPU simulation.

### Development history (s18–s22)

Before each experiment we wrote the plan and the decision criteria, and only then looked at the results. Plans are in `plans/PLAN_S18.md` to `plans/PLAN_S22_ja.md` (Japanese working notes), results in `results/followup6/`.

| Experiment | What was tested | Maps | Pre-set primary criterion | Result |
|---|---|---|---|---|
| s18 stage 1 | Per-state update rates allocated by a priority (change probability × occupancy), with a fixed budget | 101–112 (16 and 24) | Lower regret than uniform thinning at the same budget | × |
| s18 stage 2 | Remaining drift × occupancy, on new maps | 113–124 (24) | Same | × (the stage-1 trend did not replicate) |
| s19 | No fixed budget: update rates from the remaining drift of the stopping rule and the occupancy | 137–148 | Fewer updates than the Follow-up 5 rule at the same regret / better than the same amount spread uniformly | ○ / × |
| s20 | Stop on a regret proxy for the current choice (ELp: window widened to the rollout length) | 149–160 | Upper bound of the update ratio < 0.9 and of the regret difference ≤ 0.0005 | ○ (16: 0.47×, 24: 0.61×) |
| s21 | Simplest form (ELs: nothing propagated downstream, action read from the averages) | 161–172 | Same | × (at 16×16 the regret was worse on 10 of 12 maps) |
| s22 | ELed (window $\tau_0$, correction propagated downstream, action read from the corrected values) as the primary method | 173–184 | Same | ○ (16: 0.34×, 24: 0.27×) |

- In the s19 ablation, most of the saving came from the occupancy factor; the remaining-drift factor added nothing visible. In s19 the tick count rose (about 1.1×).
- ELed was picked after seeing the s20 results, where it was a secondary comparator (s20 is the exploratory selection set). In s21 it ran as a secondary comparator on additional held-out maps, and s22 was the first test in which it was fixed as the primary method beforehand (the confirmatory test).
- ELs broke down in s21, while the s20 ablations that removed "propagate downstream" and "read the action from the corrected values" one at a time showed almost no difference. Our reading, that removing both at once makes the rule stop too early, is a guess we have not tested.

### Setting

Environment, agent model and network are those of Follow-up 5 (Windy Gridworld-type wind maze, $\gamma=1-1/(2n)$, $K=n$ replicas, warm start at every step). Changes:
- **Scenarios**:
  - Blocked passage: a 3×3 obstacle at 2/3 of the first shortest path. Used for the primary criterion.
  - Weak change: a change after which the best actions hardly change (value of knowing the change $<0.01$).
  - No change.
  - s18 and s19 also used a detour scenario (a gust band that forces a detour). Most of its regret comes from not yet knowing about the change, and the allocation of computation makes little difference there, so it was dropped from s20 on.
- **Maps**: made by the same generator as in Follow-ups 3–5 from seeds not used before. They are not a different kind of maze.
- **Problems**: 4 per map for the blocked passage, 2 for the others. From s20 on, each blocked-passage problem was run twice with different seeds.
- **Deadline**: $8n$ updates per step, with the Follow-up 5 carry-over of held-out updates to steps where the model changed.
- **Warm-up**: the warm-up before the start is the one stopped by the Follow-up 5 rule ($\delta=2.5\%$), shared by all agents. ELed also starts from this $\delta$ warm-up.
- **Measures**:
  - Regret: mean regret, against the true-world optimal $Q$, of the action taken at each step after the change.
  - Updates: total p-bit updates after the change.
  - Ticks: synchronous update rounds after the change.
  - CPU seconds: measured separately for the stopping computation and for the sampling.
- **Decision**: paired comparison. Problems and the two runs are summed (regrets averaged) within a map, and the one-sided 95% upper bound comes from a percentile bootstrap that resamples the 12 maps with replacement (2000 resamples). Both 16×16 and 24×24 must pass (an intersection-union decision, so no multiplicity correction across the two sizes). With only 12 independent maps per size, the finite-sample coverage of the percentile-bootstrap bounds is uncertain.

### The stopping rule (ELed)

**Symbols**:
- $m_s$: long time average of the p-bits of state $s$ (the value of Follow-up 5).
- $P(j\mid s,a)$: the agent's model transition probability.
- $W_s$: estimated variance of the estimation error of the time average $m_s$. It is the squared-weight sum of the exponential moving average times an autocorrelation inflation that assumes AR(1), as in Follow-up 5. We have not checked how close the actual autocorrelation is to AR(1).
- $o_s$: rollout occupancy (time average).
- $G$: the set of goal states. $\Phi$, $\varphi$: the standard normal distribution and density functions.
- $\tau_0=20$ (as in Follow-ups 3–5).

**At every tick** (after one sampling update of $m$):
1. $Q_m(s,a)=\sum_j P(j\mid s,a)\,m_j$ and $a_s=\arg\max_a Q_m(s,a)$.
2. Residual: $b_s=\gamma\max_a Q_m(s,a)-m_s$ (0 at the goal). The only reward is 1 at the goal, so this is also the residual for the current policy $a_s$.
3. Correction propagated from downstream: $\Delta_s\leftarrow b_s+\gamma\sum_j P(j\mid s,a_s)\,\Delta_j$. One hop per tick, the same speed as the values themselves. The policy $a_s$ is re-read from $m$ at every tick, so while it is still changing this is not the evaluation of a fixed policy; once $a_s$ is stable, $m+\Delta$ approaches that policy's value (not the optimal value). The action finally taken, $r_s$ below, is read from $m+\Delta$ and need not equal $a_s$, so $\Delta$ approximates the value of the greedy policy from $m$, not of the policy that is actually followed. $\Delta$ and $V^\Delta$ below start at 0 at the start of an episode and are carried across agent steps, also across a change of the model (we did not test resetting them at a change).
4. Variance of the correction: $V^b_s=W_s+\gamma^2\sum_j P(j\mid s,a_s)^2W_j$ and $V^\Delta_s\leftarrow V^b_s+\gamma^2\sum_j P(j\mid s,a_s)^2V^\Delta_j$. This treats all errors as independent and leaves out the covariances (between $m_s$ and $m_j$, and between $b$ and $\Delta$). For a state that returns to itself, for example, it does not give the true variance.
5. Corrected values: $Q_2(s,a)=\sum_j P(j\mid s,a)(m_j+\Delta_j)$, with $V_Q(s,a)=\gamma^2\sum_j P(j\mid s,a)^2V^\Delta_j$. $V_Q$ is only an uncertainty proxy: $V^\Delta_j$ contains $W_j$ through $V^b_j$, but the covariance between $m$ and $\Delta$ and all cross-state covariances are omitted, so it is not the full variance of $m+\Delta$.
6. Chosen action $r_s=\arg\max_a Q_2(s,a)$. $c_s$ is the action with the largest $Q_2$ other than $r_s$; the gap is $g_s=Q_2(s,c_s)-Q_2(s,r_s)\le0$ and the noise $\sigma_s=\sqrt{V_Q(s,c_s)+V_Q(s,r_s)}$ (no covariance).
7. Regret proxy (expected improvement): $\mathrm{EI}_s=g_s\Phi(g_s/\sigma_s)+\sigma_s\varphi(g_s/\sigma_s)$. This is a pairwise Gaussian approximation against the single highest-mean alternative. It is in general not the expected regret over all other actions, $E[\max(0,\max_{a\ne r_s}Q(s,a)-Q(s,r_s))]$. It also ignores the selection effect of choosing $r_s$ and $c_s$ from the same noisy estimates, and $\sigma_s$ is an approximate uncertainty measure, not the exact standard deviation of the gap.
8. Occupancy weighting: $L_t=\sum_{s\notin G} w_s\,\mathrm{EI}_s$ with $w_s=o_s/\sum_{s'\notin G}o_{s'}$.
9. **Stop** when, after more than $\tau_0$ ticks within the agent step, $|L_t-L_{t-\tau_0}|\le \mathrm{sd}(L_{k}-L_{k-1})\sqrt{\tau_0}$. The sd is the population standard deviation (ddof=0) of the $\tau_0$ successive differences in the window; the history of $L$ is cleared at every agent step. The right-hand side is how far a random walk with independent increments of that spread moves in $\tau_0$ ticks. The increments of $L_t$ are not independent, so this is a heuristic yardstick, not a statistical convergence test. There is no threshold on $L$ itself, so the rule also stops when $L$ stays large but stops moving. Otherwise the deadline stops it.

**Implementation inconsistency**: in the code, $Q_2$ is written without the factor $\gamma$ while $V_Q$ carries $\gamma^2$. The chosen action (argmax) is unaffected, but the gap $g_s$ is $1/\gamma$ times too large relative to the noise (about 3% at 16×16 and 2% at 24×24), which can change EI and the stopping time. EI is nonlinear in $g$ and $\sigma$, so the 2–3% scale difference is not a bound on the change in stopping time; we have not measured the direction or size of the effect. Fixing it would make a different rule, so every result here is from the code with this inconsistency. The corrected rule, ELed2, is evaluated in Follow-up 7.

**Code**: `think` in `code/followup6/s20rule.py` (the `ei_stop` branch). The agent is defined in `agents` in `code/followup6/s19.py` (`ELed`: `signed`, `signed_var`, `bread`, `ei_stop`, `dread`).

**Borrowed and new**:
- Thinking about computation in terms of how much the current choice might lose is inspired by rational metareasoning ([Russell & Wefald 1991](https://doi.org/10.1016/0004-3702(91)90015-C); [Lieder & Griffiths 2017](https://doi.org/10.1037/rev0000075)). We do not compute the value of computation (the expected improvement from continuing, weighed against its cost); the rule stops on stabilization of the estimate.
- The form of the expected-improvement expression is borrowed from Bayesian optimization (EGO, [Jones et al. 1998](https://doi.org/10.1023/A:1008306431147)); sharing the formula does not give it EGO's theoretical properties. Related work on sequential selection under uncertainty includes the knowledge gradient ([Frazier et al. 2008](https://doi.org/10.1137/070693424)), which values an extra measurement by the improvement it brings to the final decision; ELed instead looks at the stability of the current regret proxy.
- The theory that bounds the regret of a greedy policy by the Bellman residual is in Williams & Baird 1993 (Northeastern University technical report NU-CCS-93-14). Our $L_t$ is an occupancy-weighted average of per-state expected improvements, a different quantity from that bound, and does not realize its guarantee.
- When to stop an MCMC run has its own literature on effective sample size and fixed-width stopping rules (e.g. [Jones et al. 2006](https://arxiv.org/abs/math/0601446), fixed-width output analysis; [Flegal et al. 2008](https://doi.org/10.1214/08-STS257)). A time average that stops moving is not the same as a correct estimate.
- Related to the per-state update frequencies tried in s18 and s19 are the optimization of scan probabilities in random-scan Gibbs samplers (Levine & Casella 2006 and others) and prioritized sweeping (Moore & Atkeson 1993). Neither is the same method as our allocation.
- New is the combination and its implementation: a regret proxy is computed only from the time averages of the p-bit Gibbs sampling (values, their noise, occupancy), and the network stops when that estimate stops moving, without per-state thresholds set from outside. Global numbers ($\tau_0=20$, the window, the deadline $8n$, the $\delta$ of the warm-up) are still set from outside.

### Results (s22, held-out maps 173–184, 1,300 episodes)

Blocked passage, relative to S17 (the Follow-up 5 rule, $\delta=2.5\%$):

| Size | Update ratio (one-sided 95% upper bound) | Regret ELed / S17 | Upper bound of the difference | Maps worse / better | CPU ratio | Decision |
|---|---|---|---|---|---|---|
| 16×16 | 0.340 (0.367) | 0.00041 / 0.00043 | +0.00008 | 6 / 6 | 0.79 | ○ |
| 24×24 | 0.268 (0.289) | 0.00018 / 0.00015 | +0.00015 | 5 / 7 | 0.51 | ○ |

- S17 with $\delta=5\%$ in the same runs used 0.87× and 0.88× the updates, at the same regret.
- ELed on the blocked passage, on three sets of held-out maps:

  | Experiment | 16×16 updates | 16×16 upper bound of the regret difference | 24×24 updates | 24×24 upper bound of the regret difference |
  |---|---|---|---|---|
  | s20 (exploratory) | 0.33 | +0.00004 | 0.27 (first seed only; for computing time this ablation was run last, once) | +0.00007 |
  | s21 (additional held-out maps) | 0.32 | +0.00010 | 0.24 | +0.00009 |
  | s22 (confirmatory) | 0.34 | +0.00008 | 0.27 | +0.00015 |

- Secondary criteria (pre-set):
  - Updates at most S17 (point estimate) with no change or a weak change: 1.16× at 16×16 with no change (×), 0.98× with a weak change, 0.89× at 24×24 with no change. All upper bounds of the regret difference were ≤ 0.0005.
  - Share of steps cut by the deadline at most S17 + 5 points: × only at 16×16 with no change (8.5% vs 0.7%), ○ elsewhere.
- Calibration of the noise estimate at the agent's state: $z=(\text{exact model gap}-g)/\sigma$ had mean 0.28 and standard deviation 0.52. In this evaluation the estimated noise was conservative in scale, and the nonzero mean shows a bias. This does not establish calibration of the regret proxy as a whole.

### What is and is not shown

- **Shown**: on the blocked-passage scenario of this maze, the rule that stops when the regret proxy from the p-bit time averages stabilizes cut the updates and ticks after the change to about 1/3–1/4 of the Follow-up 5 rule, within the pre-set absolute margin. The pre-specified confirmatory test is one set of 12 maps at each of two sizes (24 map–size instances); the exploratory and additional sets before it showed the same trend.
- **Not shown**:
  - The same regret in relative terms (at 24×24 the upper bound of the regret ratio is 2.11).
  - How well the estimate $L_t$ predicts the true regret (not tested directly).
  - Savings when nothing changes.
  - That it beats the Follow-up 5 rule with a looser $\delta$ on every scenario.
  - A general speed-up on a CPU.
  - Other sizes or other environments.
  - A comparison with standard planners (LRTDP, prioritized sweeping). In s18, prioritized sweeping with the same number of backups was better (it backs up with the exact expectation of the model, so one backup weighs more). The s19 version stopped in an unsuitable way and was not a usable reference. This comparison was made in Follow-up 7.

### Reproduce

```bash
cd code/followup6
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # required: multi-threaded BLAS changes the numbers
# one s22 map (16x16, blocked passage, 4 problems x 2 runs, 5 agents): about 6 minutes on one core
python s19.py --size 16 --maps 173 --kinds block --agents S17_d0.025,S17_d0.05,ELed,vi_model,vi_true --set '{"s20_reps":2,"s20_reps_side":1}' --out ../../out_s22
# decision tables from the saved results (seconds)
cd ../../results/followup6 && tar xzf s22_main_raw.tgz && python ../../code/followup6/analyze20.py s22main 173 184 ELed
```

Colab (no Google Drive needed): [https://colab.research.google.com/drive/1CqpX4CVw55RZz5cDG1YXlswQc6sMmQ_P](https://colab.research.google.com/drive/1CqpX4CVw55RZz5cDG1YXlswQc6sMmQ_P) (`colab/followup6_colab.ipynb`, built by `colab/build_nb_followup6.py`). It has a quick check (one problem of map 173; the five agents match the saved values), all of s22 at 16×16 (about 1.5–2 CPU hours), and a cell that recomputes every table of s20–s22 from the saved results.

**Files**:
- Code `code/followup6/`:
  - `s18.py`: update rates allocated by priority (s18).
  - `s19.py`: episodes, the list of agents, variable update rates (s19), and the repeated runs of s20–s22.
  - `s20rule.py`: the regret-proxy stopping rule.
  - `analyze18.py` to `analyze20.py`: summaries.
  - `worker_*.sh`: restartable run scripts.
- Results `results/followup6/`: raw data per experiment (one JSON per episode) as tar.gz, with summary tables and Japanese result notes.
- Plans `plans/PLAN_S18.md`, `PLAN_S18_stage2_ja.md`, `PLAN_S19_ja.md` to `PLAN_S22_ja.md` (Japanese working notes).

## Follow-up 7: operation-count comparison with standard planners, and count-based variants (2026-12-24)

**Technical report.** Follow-ups 5–7 are written up as an English technical report, [report/report.pdf](report/report.pdf) (source [report/report.md](report/report.md); Zenodo, DOI [10.5281/zenodo.25604251](https://doi.org/10.5281/zenodo.25604251)), which gives the setting, the stopping rule, both experiments below, a break-even energy analysis under an assumed energy table, and the limitations in full. This section is a short summary; the numbers are those of the report.

**s23: a corrected rule and a comparison with standard planners** (plan `plans/PLAN_S23_ja.md`; review notes `plans/review_plan_s23_1224_ja.md`, Japanese).
- ELed2 corrects two errors of ELed found in a code review: the missing factor $\gamma$ in $Q_2$ (Follow-up 6) and double counting of shared successor states in the variance of the gap, now $\gamma^2\sum_j(\hat P_c-\hat P_r)_j^2\sigma_j^2$ (a diagonal approximation). On the s22 maps it used 0.27× and 0.22× the updates of S17 after a blocked passage, with the upper confidence bounds of the regret difference inside the margin. These maps were reused, so this is not a new confirmatory test.
- Standard planners on the agent's own table, warm-started at every step: value iteration (Jacobi and Gauss–Seidel), prioritized sweeping and LRTDP with tolerances $arepsilon$ = 0.05, 0.0125 and 0.003, and RTDP with 2, 8 and 32 trials per step. Cost is counted by operation category from the array sizes the code touches (`code/followup7/ops23.py`), including stopping tests and the work after the table changes.
- Held-out maps 185–196, one run per problem, at a reduced scale agreed before the run. In the blocked-passage scenario no method, not even exact value iteration on the agent's model, met the pre-registered accuracy target, because regret there was dominated by model error; the pre-registered cost ratio could be computed only without a change: 6.8×10³ (16×16) and 2.5×10⁴ (24×24) times the counted operations of the reference planner.
- Post hoc, measuring planning error (the agent's post-change regret minus that of exact value iteration on its own model), the lowest-cost tested standard-planner setting with no larger mean planning error than ELed2 was always prioritized sweeping, and the network needed 1.8×10³ to 2.5×10⁴ times its counted operations. Native p-bit operations (the multiply-accumulates of each replica's input and the bit decisions) are 29% (16×16) and 38% (24×24) of ELed2's counted operations; the rest is the exact computation of action values and of the stopping rule at every tick.

**s24: replacing the exact computations with counts of unit states** (development maps 101–106; plan `plans/PLAN_S24_ja.md`, Japanese).
- Replacing only the stopping rule kept the planning error close to ELed2's, but 28–50% of steps ran to the deadline. Choosing actions by counts raised the planning error by more than ten times; replacing all components raised it further, and one pre-specified round of corrections (a double estimator, ignoring count gaps within binomial noise, sampling all actions only where the decision is unstable) reduced it but did not meet the criterion. The held-out stage was not started.
- Under an assumed 45 nm energy table (Horowitz 2014), the network would match the cheapest standard planner only if all other operations were free and a native p-bit operation cost at most about 0.1–7 fJ; once the other operations are counted it does not break even at any value of that energy. This is a sensitivity analysis on counted operations, not a hardware measurement.

**What this shows.** On a small tabular maze, where exact planning is cheap, the present design needs three to four orders of magnitude more counted operations than standard planners, and most of its cost lies outside the native p-bit operations. Nothing here is evidence about p-bit hardware in general or about large planning problems.

**Files.** Code `code/followup7/` (`planners23.py` standard planners, `ops23.py` operation counting, `s24.py` count-based variants and energy model, `analyze23_*.py`, `breakeven24.py` summaries); agents are added to `code/followup6/s19.py` (`ELed2`, `VIj_*`, `VIgs_*`, `PSm_*`, `LRa_*`, `RTDP_*`, `Ra`, `Rs`, `Rall`, `Rall2`). Results `results/followup7/` (summaries, raw data as tgz, Japanese result notes). Reproduction commands are in the report.

Colab (no Google Drive needed): [https://colab.research.google.com/drive/1Bm7yorue8IrwktFYYeVBOriKA-QzUWsx](https://colab.research.google.com/drive/1Bm7yorue8IrwktFYYeVBOriKA-QzUWsx) (`colab/followup7_colab.ipynb`, built by `colab/build_nb_followup7.py`). It has a quick check (two problems of held-out map 185; ELed2, prioritized sweeping and exact value iteration match the saved regret and operation counts), a cell that recomputes the tables of the report from the saved raw results, and an optional rerun of one held-out map with every method (about 15 CPU minutes).

## Separate line: sampling and learning with the Gibbs distribution of a congestion game (2026-12-25)

**Technical report:** [report/crowd/report.pdf](report/crowd/report.pdf) (source [report/crowd/report.md](report/crowd/report.md); Zenodo, DOI [10.5281/zenodo.25618758](https://doi.org/10.5281/zenodo.25618758)). This line does not use the maze. Logit route choice in a finite-population congestion game has a Gibbs distribution with the discrete Rosenthal potential as energy (conditional stochastic user equilibrium), so the standard classical method is itself Gibbs sampling. We asked three questions in turn, with criteria written before each run.

- **Sampling.** Binary units with a one-hot penalty and fully simultaneous updates failed. A random-scan independent-set block Gibbs sampler (travelers whose candidate routes share no link are updated together) kept the target distribution. Its idealized parallel-update ESS ratio relative to single-traveler Gibbs updates was 18.8–23.8 on a synthetic 3,000-traveler demand on the Chicago Sketch topology, close to a post hoc bottleneck heuristic 1/f; on Sioux Falls it was much lower.
- **Learning.** In 24-traveler instances small enough for exact enumeration, capacities estimated from the full likelihood of day-level link counts predicted the distribution after a link closure better than a fit to mean counts in only 11–15 of 24 conditions over three runs (threshold 16), although the full likelihood identified more parameters (Fisher information rank 14–15 of 19 against 6).
- **Deciding.** The capacity increase that minimizes expected travel time differed meaningfully from the one that minimizes a tail-risk measure in 4 of 40 conditions (threshold 8), so we stopped.

All results are CPU simulations (NumPy/Numba); no p-bit hardware was used. **Files.** Code `code/crowd/`, raw results and Japanese result notes `results/crowd/` (with `MANIFEST.md`, which maps each reported number to its script and result file), plans written before each run `plans/crowd/` (Japanese). Network data for the Sioux Falls and Chicago runs are from the public TransportationNetworks repository (set `TN_DIR`).

## Separate line: Thompson sampling with Ising-type posteriors on a road network (2026-12-25 to 12-26)

**Technical report:** [report/ts/report.pdf](report/ts/report.pdf) (source [report/ts/report.md](report/ts/report.md)). Each road segment of an n×n grid is congested or free, the congestion pattern is drawn from a ferromagnetic Ising prior on the line graph, and only the travel times on the chosen route are observed (semi-bandit feedback). The posterior is again an Ising model, so each day of Thompson sampling needs one sample from a strongly correlated binary distribution, the kind of operation p-bit networks are designed for. Each stage had a dated plan with pre-specified criteria.

- **Does correlation help?** Not with weak coupling and 300 days (0/8 conditions). With strong coupling, medium SNR and 1000 days, TS with the exact correlated posterior had 0.45–0.70 times the regret of independent baselines on 16×16 grids, but the criterion was met in only 2 of 4 conditions (8×8 was underpowered).
- **Samplers at equal operation budgets.** Exact sampling by monotone coupling from the past was not competitive per counted operation; mean field and SMC with few particles sometimes had lower regret than exact sampling. A warm-started Gibbs chain with 16 sweeps per day had lower regret than Swendsen–Wang within its budget, and passed the confirmatory test on new instances (16×16, J = 1.2 only); the result held when the observation noise was drawn independently per instance.
- **One sweep per day** failed its thresholds (1.19 times the regret of exact sampling). A queue-driven local update was shown not to leave the posterior invariant.

All results are CPU simulations (NumPy/Numba) with an implementation-independent operation count; no p-bit hardware was used. **Files.** Code `code/ts/`, raw results `results/ts/`, plans and result notes written before and after each run `plans/ts/` (Japanese).

Colab (no Google Drive needed): [https://colab.research.google.com/drive/1zwwBehELgIPqdksLXppW7d9OmwkIzxe1](https://colab.research.google.com/drive/1zwwBehELgIPqdksLXppW7d9OmwkIzxe1) (`colab/ts_colab.ipynb`, built by `colab/build_nb_ts.py`). It clones the repository, reruns two instances and checks that regret and operation counts match the saved runs exactly (under a minute), and recomputes every table of the report from the saved raw results.

## Separate line: greedy route choice on a changing grid, five pre-registered studies (2026-12-27 to 12-30)

**Technical report:** [report/dw/report.pdf](report/dw/report.pdf) (Markdown: [report/dw/report.md](report/dw/report.md)). The congestion pattern of an 8×8 grid road network follows an Ising prior and changes over time (Glauber dynamics at rate ρ per edge per day); only the chosen route is observed. A warm-started Gibbs sampler tracks the belief, and the route is chosen greedily. Each study was pre-registered on OSF before its evaluation data existed, and each analysis was run once.

- **Q1** ([osf.io/4keba](https://osf.io/4keba)). 1024 Gibbs sweeps per day instead of 16 improved next-day predictive log loss by about 11% (0.894, 95% CI 0.889 to 0.899), but greedy regret was 11% higher.
- **EX1** ([osf.io/g4q6c](https://osf.io/g4q6c)). Deciding on the mean of one random 16-sweep block of the 1024-sweep chain cut greedy regret by about 38% in a slowly changing environment (0.620, 0.544 to 0.706) and raised it in a fast-changing one (1.179). We interpret the leftover Monte Carlo error as acting as exploration; mixing in random routes did not help. A role for the correlation of the errors was not shown.
- **EX2** ([osf.io/fw8h2](https://osf.io/fw8h2)). A rule that sets the averaging window b (the number of consecutive sweeps averaged for the decision) from the agent's route-switching history beat the best fixed b by about 4% (0.959, 0.938 to 0.982); the belief used the true ρ. The primary hypothesis was changed after seeing results on the power-analysis seeds (disclosed).
- **T1** ([osf.io/fk82v](https://osf.io/fk82v)). With a fixed wrong ρ in the belief, the same rule had about 5% higher regret than the fixed b (1.046, 1.033 to 1.059).
- **T2a** ([osf.io/9ehyd](https://osf.io/9ehyd)). Estimating ρ online and using it for both the belief's forgetting and a table of the best b per ρ gave about 4% lower regret than a fixed b under the same estimated belief (0.962, 0.948 to 0.977); the improvement came from faster-changing settings, with a loss in the slowest one, and is not shown to come from matching b to the true ρ.

The gains from choosing the averaging window (EX2, T2a) are small. The main evaluations use one grid size and one observation model; only the Q1 prediction result was checked on 16×16. No p-bit hardware was used. **Files.** Code `code/dw/`, raw results `results/dw/`, plans, records of the AI reviews and result notes `plans/dw/` (Japanese, OSF texts in English).

Colab (no Google Drive needed): [open in Colab](https://colab.research.google.com/github/mst-design2020/pbit-local-world-model/blob/main/colab/dw_colab.ipynb), `colab/dw_colab.ipynb` (built by `colab/build_nb_dw.py`). It reruns one saved run from each of EX1, EX2, T1 and T2a and checks that the regret matches exactly, reruns a reduced T2a comparison (8 seeds), and can recompute the registered analyses of EX1, EX2, T1 and T2a from the saved results (Q1 is not covered).

## Separate line: energy of stochastic-MTJ p-bit hardware for particle filtering (2026-12-30 to 12-31)

**Technical report:** [report/phys/report.pdf](report/phys/report.pdf) (Markdown: [report/phys/report.md](report/phys/report.md)). The study compares the modelled energy of a particle filter that uses p-bits built from thermal stochastic magnetic tunnel junctions (sMTJs) with digital implementations at matched accuracy. The world is a 4×4 periodic Ising field at the critical temperature under continuous-time Glauber dynamics, observed at four sites through a noisy channel. Accuracy is measured against the exact filter on all 2¹⁶ states.

- **H1** ([osf.io/87w5x](https://osf.io/87w5x)). A bootstrap particle filter with N = 128 had a normalized error within 10% of the exact-to-prior gap on both scores; mean-field and 2×2 block filters did not (the block filter failed narrowly, on the sensor score only).
- **P4b** ([osf.io/3ymfd](https://osf.io/3ymfd)). In a hybrid filter, an sMTJ-cell network performs the particle propagation between observations, and weighting and resampling are digital. It met the same accuracy rule at all five tested values of the ratio of clock interval to device correlation time (τ/τ_c = 1 to 100). Its modelled energy was a median of 22 times (5–95% over parameter draws: 4.8–116) that of the cheaper of two digital particle filters modelled on a 7 nm ASIC (chosen per parameter draw). About 89% of the hybrid's energy is cell static power multiplied by the time the cells run. Under the registered decision rule, the result shows no modelled energy advantage for the hybrid on this world.
- **Post-hoc map** (not registered). At the assumed cell powers, the median ratio falls below 1 only at the shortest correlation times explored, about 2 ns or less. The lowest median on the explored grid is 0.94. There most of the remaining cost is post-resampling data movement, and the model assigns the same gather cost to the hybrid and the digital filters, so the near-parity result depends on this assumption and is not a general hardware limit.

Follow-up (P5 stage 0, not registered; report §7a): if the weighted sum is computed in an analog crossbar, an sMTJ tilted by voltage and read only at the sampling instant can be cheaper than a random-number generator plus comparator when the device is fast (about five times at 8-bit resolution and 8 ns; a loss at 4-bit resolution and 65 ns; these points combine the speed of one reported device with the power of another). Against an all-digital update that step is 1.5% of the energy with 16 couplings (median), so no route to a large energy advantage was found.

Follow-up (stage 0′, commit-frozen, not registered; report §7b–7c): with 4 or 8 couplings per p-bit, an sMTJ p-bit with an analog local-field sum used 1.35–1.5 times less energy per update than an all-digital p-bit with weights in registers, and 1.25–1.44 times less than the same analog sum with an ordinary random-number generator, short of the pre-set factor of two (about four times against SRAM weights, mostly from where the weights are kept). In learning, with weights written every 10 updates, the sMTJ design used more energy than the register-weight digital p-bit (0.83–0.89). The decision rule was made stricter after a reviewer saw indicative values; this is disclosed in the plan.

Follow-up (P2 stage 0, commit-frozen, not registered; report §7d): as a question that does not depend on energy, we measured with exact filters whether a sampler that adapts to the world's speed could gain anything when the Glauber rate switches unannounced between two values. A filter with one fixed rate came close to the exact Bayesian filter (on the hidden sites the gain was at most 1.6% of the prior-to-Bayes gap), and even a filter told the true switches gained little. None of the six settings met the pre-set conditions, so no adaptive-speed method was built or tested. Results: [plans/phys/p2/RESULT_P2s0_0101.md](plans/phys/p2/RESULT_P2s0_0101.md).

An earlier, non-hybrid design (P4a: frozen in a commit but not preregistered, and on a different task) cost about 4.7×10⁴ times the cheapest conventional filter. All cell-energy estimates depend on the stated device assumptions; no device or circuit was built. Plans, review logs and result notes are in `plans/phys/`, code in `code/phys/`, outputs in `results/phys/`.

Colab (no Google Drive needed): [open in Colab](https://colab.research.google.com/github/mst-design2020/pbit-local-world-model/blob/main/colab/phys_colab.ipynb), `colab/phys_colab.ipynb` (built by `colab/build_nb_phys.py`). In about 5 to 10 minutes it reruns the registered P4b counting step on all 24 counting seeds (which also re-runs the H1 particle filter at N = 128 against the stored H1 outputs), recomputes the energy estimate and the post-hoc map from the rerun counts, and checks that every output matches the saved files exactly. The H1 evaluation and the P4b selection steps (several CPU hours) are not covered.

## Computational details

These formulas describe what the code computes. `code/check_formulas.py` checks the code against them (end of this section).

**Symbols.**

| Symbol | Meaning |
|---|---|
| $s=(x,y,v_x,v_y)$, $a$ | State (position and velocity, $v \in \lbrace -1,0,1 \rbrace$) and action (5 actions: stay, ±x, ±y) |
| $c$ | Clamped input of one conditional RBM: the 3×3 obstacle neighbourhood (9), the velocity (6, one-hot per axis), the action (5, one-hot), and the one-hot predictions of the variables predicted before it (3 each) |
| $g \in \lbrace dx, dy, v_x', v_y' \rbrace$ | The four output variables, each with 3 values |
| $y$ | One-hot value of one output variable (3 units, exactly one is 1) |
| $h$ | Hidden units of one conditional RBM (64, binary) |
| $W_c, W_y, B, b_y, b_h$ | Weights and biases of one conditional RBM |
| $o_1,\dots,o_4$ | The prediction order (a permutation of the four variables) |
| $\sigma$, $\mathrm{softplus}$ | $\sigma(z)=1/(1+e^{-z})$, $\mathrm{softplus}(z)=\log(1+e^{z})$ |
| $P(s'\mid s,a)$ | The transition table: the learned probability of moving from $s$ to $s'$ |
| $w_k^{(r)}(s)$ | Whether state $s$ is reachable after iteration $k$ in replica $r$ (0 or 1) |
| $D(s)$ | The first iteration at which $s$ became reachable, averaged over $R=32$ replicas |

**Conditional RBM.**

$$
E(y,h;c) = - c^\top W_c h  -  y^\top W_y h  -  b_h^\top h  -  c^\top B y  -  b_y^\top y,
\qquad p(y,h\mid c) \propto e^{-E(y,h;c)}
$$

Summing out $h$ gives

$$
p(y\mid c) = \mathrm{softmax}_y\Big( c^\top B y + b_y^\top y + \sum_{j} \mathrm{softplus}\big((c^\top W_c + y^\top W_y + b_h)_j\big) \Big).
$$

**Learning (contrastive, clamped minus free).** For each parameter $\theta$, with a mini-batch of 100 and Adam (learning rate 0.003),

$$
\Delta\theta  \propto  \Big\langle -\tfrac{\partial E}{\partial \theta} \Big\rangle_{y = y_{\text{data}},  h \sim p(h\mid y,c)}  -  \Big\langle -\tfrac{\partial E}{\partial \theta} \Big\rangle_{(y,h) \sim p(y,h\mid c)} .
$$

The first term uses $\mathbb E[h \mid y_{\text{data}}, c] = \sigma(c^\top W_c + y_{\text{data}}^\top W_y + b_h)$.
- **K=0:** the free term is computed exactly from $p(y\mid c)$ above and $\mathbb E[h\mid y,c]$ for each of the 3 values of $y$. This equals the exact gradient of $\log p(y_{\text{data}}\mid c)$.
- **K=100:** starting from $y_{\text{data}}$, 100 Gibbs sweeps ($h \sim p(h\mid y,c)$, then $`y \sim p(y\mid h,c)`$); the free term averages over the sweeps, using the sampled $y$ and $\sigma(\cdot)$ for $h$.

**Prediction (time-averaged marginals).** After 20 burn-in sweeps, over the next 180 sweeps $t$,

$$
\hat p(y\mid c) = \frac{1}{180}\sum_{t} p(y\mid h_t, c), \qquad p(y\mid h,c) = \mathrm{softmax}_y\big(h^\top W_y^\top y + c^\top B y + b_y^\top y\big).
$$

**Chain of conditional RBMs.** The $k$-th model predicts variable $o_k$ with the predictions of $o_1,\dots,o_{k-1}$ clamped as extra input:

$$
P(dx, dy, v_x', v_y' \mid s, a) = \prod_{k=1}^{4} \hat p_k\big(y_{o_k} \mid c,  y_{o_1}, \dots, y_{o_{k-1}}\big).
$$

The order is chosen greedily: for each remaining variable a model is trained on 80% of the data, and the variable whose model is most accurate on the other 20% comes next.

**Transition table.** For every state and action of the test map, the 81 joint outcomes give 81 next states $s'$. Outcomes that would leave the map's outer border get probability 0 and the rest are renormalised. This, and querying every cell, uses the map's layout.

**Backward reachability sampling.** Replica $r$ starts with only goal states reachable ($w_0^{(r)}(s)=1$ if $s$ is at the goal). For $k = 1, 2, \dots, 3n+1$, every state not yet reachable becomes reachable with probability

$$
\Pr\big[w_k^{(r)}(s)=1\big] = \max_a \sum_{s'} P(s'\mid s,a)  w_{k-1}^{(r)}(s'),
$$

and $D(s)$ is the iteration of first reachability, averaged over the $R=32$ replicas ($3n+2$ if never reached). Iteration stops 3 iterations after the current state is reachable in every replica. The agent then takes

$$
a^* = \arg\min_a \sum_{s'} P(s'\mid s,a)  D(s')
$$

(ties broken uniformly at random). With online correction, if the observed next state differs from the most likely predicted one, the table entry for $(s,a)$ is replaced by the observed transition and $D$ is recomputed from the new state. With a deterministic table, $D(s)$ is exactly the number of steps to the goal (backward breadth-first search); with a probabilistic table it is a sampled first-passage time.

**Baselines.** MLP chain: the same chain and order selection with MLPs (one hidden layer of 64 ReLU units, softmax output, cross-entropy, Adam 0.001, 30 epochs). MLP-81: one MLP (128 hidden) with a softmax over the 81 joint outcomes. MLP: one MLP (128 hidden) with four independent 3-way softmax outputs, multiplied together. BFS: breadth-first search on the most likely next state of the p-bit chain's table, with the same online correction.

**Formulas and code.**

| Formula | Code |
|---|---|
| $E$, $p(y\mid c)$, learning (K=0 and K>0) | `SmallRBM.grad` in `code/chain.py` (`K == 0` branch is the exact version) |
| Prediction $\hat p(y\mid c)$ | `SmallRBM.predict` in `code/chain.py` |
| Order selection | `Chain.fit` in `code/chain.py` |
| Chain product, 81 outcomes | `Chain.joint` in `code/chain.py` |
| Table and renormalisation | `BigRoom.sparse_table_joint` in `code/big.py` |
| Backward reachability sampling, $D(s)$ | `wet_map` in `code/big.py` |
| $a^*$ and online correction | `run_wet` in `code/big.py` |
| MLP chain, MLP-81, BFS | `train_mlp`, `run_bfs` in `code/fair_run.py` |
| Environment and its rules | `BigRoom.step` in `code/big.py` |

Function and file names containing `wet` and `room` are left over from development.

**What comes from prior work and what is our own design.**

| Part | Borrowed idea (source) | Our own choices |
|---|---|---|
| Conditional RBM for dynamics | Taylor, Hinton & Roweis 2006 | One-hot 3-valued output units; inputs are the local observation, velocity and action, not past frames |
| Contrastive learning | Boltzmann machine learning (Ackley, Hinton & Sejnowski 1985); contrastive divergence (Hinton 2002) | The exact free phase for 3-valued outputs (K=0); hidden units averaged as probabilities (K=100) |
| Answering outputs one after another | Classifier chains (Read et al. 2009); autoregressive factorisation (MADE, Germain et al. 2015) | The chain built from conditional RBMs; the order chosen greedily on held-out data |
| Local rule shared across positions | Learning to Simulate (2020); Growing Neural Cellular Automata (2020); Schema Networks (2017) | Training on 8×8 maps and planning on 16×16 and 32×32 maps without retraining |
| Backward propagation from the goal | Breadth-first search; value iteration; prioritized sweeping (Moore & Atkeson 1993) | Bernoulli reachability indicators with the max over actions; first-reachability iteration averaged over replicas as the distance; early stop |
| Correcting the model while acting | Dyna (Sutton 1990) | Overwrite one table entry and recompute the plan |
| Decision rule | – | Within 1 point of the MLP chain and MLP-81 on the per-map mean is "comparable" (fixed before the runs) |

**Checking the code against these formulas.** `cd code; python check_formulas.py` (about 30 seconds on one CPU core). Result:
- the K=0 gradient equals the exact gradient of $\log p(y\mid c)$ computed by listing every hidden state (difference $3\times10^{-10}$);
- the K=100 gradient averaged over 300 runs approaches it (difference 0.002);
- the Gibbs time average approaches the exact $p(y\mid c)$ (difference 0.002, 20,000 sweeps);
- `Chain.joint` sums to 1 and matches the exact product of conditionals (difference 0.002);
- with a deterministic table, the sampled $D(s)$ equals the backward breadth-first-search distance exactly.

## Related work and what is different

- **Local rules, zero-shot transfer and planning (closest):** Schema Networks (Kansky et al., ICML 2017, arXiv:1706.04317). It learns local causal rules and carries planning to new layouts without retraining. Its rules are learned as logic factors, not with a Boltzmann machine, and it plans by inference over the factor graph.
- **Learning local rules that generalize to larger worlds:** Learning to Simulate (Sanchez-Gonzalez et al., 2020, arXiv:2002.09405) and Growing Neural Cellular Automata (Mordvintsev et al., 2020), which learn a shared update from a 3×3 neighbourhood. Both use neural networks.
- **Planning inside a network by propagating values from the goal on a grid:** Value Iteration Networks (Tamar et al., NeurIPS 2016, arXiv:1602.02867), which run value iteration with local convolutions in grid mazes.
- **Local prediction learning that leads to planning:** Stöckl, Yang & Maass, "Local prediction-learning in high-dimensional spaces enables neural networks to plan", Nature Communications (2024), doi:10.1038/s41467-024-46586-0.
- **Recent, close in spirit (found after publishing):**
  - Etcheverry et al., "Reasoning with Neural Cellular Automata" (arXiv:2609.36126, 2026): neural cellular automata with strictly local, asynchronous and stochastic updates solve large mazes and generalize to larger grids; stochastic perturbation in training helps that generalization.
  - Kong et al., "Learning to Plan from Random Exploration" (arXiv:2609.38383, 2026): from random-walk exploration, a conditional energy-based model scores progress toward the goal and a separate local dynamics model predicts action outcomes, then the agent replans each step.

  Both are neural networks; neither learns action-conditioned dynamics with a (p-bit) Boltzmann machine.
- **Answering outputs one after another:** classifier chains (Read et al., 2009) and MADE (Germain et al., ICML 2015). Our chain is a classifier chain made of conditional RBMs, with the order chosen on held-out data.
- **Conditional RBMs for dynamics:** Taylor, Hinton & Roweis 2006. A generative model used for Dyna-style planning: Faulkner & Precup 2018 (arXiv:1805.10129, a deep belief network over features).
- **Planning by backward propagation from the goal:** prioritized sweeping (Moore & Atkeson 1993) and planning as inference (Attias 2003; Toussaint 2009). Backward reachability sampling computes finite-horizon reachability on the learned transitions as a Bernoulli-sampled wavefront. It is related to Bellman-style backward recursion, but it is not the same algorithm as standard value iteration or prioritized sweeping.
- **p-bit hardware training Boltzmann machines:**
  - Niazi et al., Nature Electronics 2024 (arXiv:2303.10728), 4,264 p-bits;
  - in-situ learning, arXiv:2102.05137 and arXiv:2504.14070;
  - denoising thermodynamic models, "An efficient probabilistic hardware architecture for diffusion-like models" (arXiv:2510.23972).

  These learn data distributions, not action-conditioned dynamics used for planning.
- **Online world-model adaptation:** JEPA-TTT (arXiv:2610.00722) and AdaJEPA (arXiv:2606.32026), both neural.
- **Position features in shared models:** CoordConv (arXiv:1807.03247).

The parts are old. As far as we searched, we did not find the same combination: a p-bit-style Boltzmann world model (trained with the clamped-minus-free rule: exactly in the main runs, with sampling (K=100) giving the same results) whose predictions are Gibbs time averages, with the prediction order chosen on held-out data, transferred zero-shot to larger maps and planned with sampled Bernoulli wavefronts. The survey notes are in `plans/` (Japanese).

## Hand-set numbers

There are no hand-written transition rules and no lists of outputs. The following numbers were chosen by hand during development (on separate development maps, before the main runs) and then kept fixed:

| setting | value |
|---|---|
| view radius | 1 (3×3) |
| hidden units | 64 per conditional RBM |
| training epochs | 20 |
| learning rate | 0.003 (Adam) |
| held-out share for choosing the order | 20% |
| Gibbs sweeps for the transition table | 200 (first 20 dropped) |
| replicas for backward reachability sampling | 32 |
| iterations of backward reachability sampling | 3n+1 |
| step limit per problem | 4n |
| MLP | 128 hidden units (64 in the MLP chain), 30 epochs, learning rate 0.001 (Adam) |

## Reproduce

```bash
pip install numpy
python summarize_fair.py            # main table above from the saved results (seconds)
python summarize.py                 # earlier steps (map seeds 1-5)
cd code
OMP_NUM_THREADS=1 python fair_run.py 1 8 ../outf     # fair comparison, map seed 1, 8x8: a few minutes on one CPU core
OMP_NUM_THREADS=1 python big_chain2.py 1 8 ../out    # K=0, map seed 1, 8x8: about 2.5 minutes on one CPU core
OMP_NUM_THREADS=1 python big_chain3.py 1 0 ../out3 100  # K=100: train only (about 30 minutes), then
OMP_NUM_THREADS=1 python big_chain3.py 1 8 ../out3 100  # test in 8x8 (use 16 or 32 for larger maps)
```

The first command reproduces `results/chain2/seed1_n8.json` exactly; this was checked with the same seed. `OMP_NUM_THREADS=1` matters, because NumPy becomes very slow without it when several runs share a machine.

Tested with Python 3.13 and NumPy 2.5.

The same code runs in Google Colab (`colab/s3_nb_fair.ipynb` for the fair comparison; `colab/s3_nb_chain.ipynb` for the chain, choose K=0 or K=100 in the first cell).

| folder | contents |
|---|---|
| `code/` | `e22_core.py` (environment and helpers), `local_rbm.py` (single conditional RBM), `chain.py` (chain of conditional RBMs), `big.py` (maps of any size, backward reachability sampling), `fair_run.py` (fair comparison), `check_formulas.py` (checks the code against the formulas), `make_figures.py` (draws the figures from a real run: map seed 1, 16×16), one script per run |
| `figures/` | the figures in this README (English and Japanese) |
| `results/` | one JSON per map seed and size: `big` (single model), `chain` (K=20), `chain2` (K=0), `chain3` (K=100), `true` (true table), `s3` (earlier same-map test), `fair` (fair comparison, map seeds 1–20) |
| `logs/` | console output of each run |
| `plans/` | the plan written before each run and the results added after it (Japanese) |
| `report/` | the English technical report on Follow-ups 5–7 (`report.pdf`, source `report.md`, figures and `make_figures_report.py`); `report/crowd/` the technical report on the congestion-game line; `report/ts/` the technical report on Thompson sampling |
| `code/crowd/`, `results/crowd/`, `plans/crowd/` | code, raw results and plans of the congestion-game line |
| `code/ts/`, `results/ts/`, `plans/ts/` | code, raw results and plans of the Thompson-sampling line |

Author: Masaya Kato (M.S.T. Design, Saiki, Oita, Japan) https://mst-design.jp/ · ORCID https://orcid.org/0009-0001-6803-654X

License: MIT
