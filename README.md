# A p-bit (Boltzmann) local world model that transfers zero-shot to larger unseen mazes

English | [日本語](README_ja.md)

**What this is:** a small, fully reproducible experiment (NumPy only, CPU) in which a network of p-bits, simulated in software as a Boltzmann machine, learns how a ball moves in a sliding-ball maze from random play, with no hand-written movement rules and without being given its position in the room. It then plans paths by letting "wetness" spread at random from the goal: like water spilled on the goal, places that get wet sooner are closer to it, so the ball is pushed toward where the water arrived earliest (a random version of the classic wavefront method for solving mazes). The network is trained in 8×8 rooms and used without retraining in new 8×8, 16×16 and 32×32 rooms it has never seen.

**Background in brief.** A *p-bit* (probabilistic bit) is a small device that keeps flipping between 0 and 1 at random, with a bias set by its inputs; many connected p-bits behave like a Boltzmann machine and settle into likely states by themselves. The AKANE Architecture (Adaptive Kinetic Attractor for Nonlinear Emergence, https://mst-design.jp/research/) is a design concept in which a small language model only talks, while a p-bit network outside it does the thinking: learning how the world works, predicting and planning, with physical fluctuation instead of arithmetic. This experiment tests the smallest version of that p-bit "head" ([Background](#background-p-bits-and-the-akane-architecture)). It is separate from the TADORI experiments in [akane-e2-experiments](https://github.com/mst-design2020/akane-e2-experiments).

**In three lines.** A ball slides until it hits a wall; you only choose which way to push. The p-bit network looks only at the 3×3 cells around the ball, its speed and the push, and learns what happens next. In rooms up to 16 times larger than the rooms it practised in (20 rooms per size), it reached the goal in every test; so did MLPs with about the same number of parameters trained on exactly the same data. **The result is a tie; we do not claim the p-bit network is better.**

**For researchers:** the model, the learning rule, the planner and their exact formulas are in [How the computation works](#how-the-computation-works), with a script that checks the code against the formulas. The pass/fail rule was written before the final runs ([How to judge these results](#how-to-judge-these-results)).

**Main findings** (one small 2D toy world; software simulation only; see [What is and is not shown](#what-is-and-is-not-shown)):

- **A chain of small conditional RBMs learns the local rule; a single one does not.** One conditional RBM answering all four outcome groups at once got about 88–91% of single steps right, mostly failing on y, which depends on whether the ball could move in x. Answering one group at a time, with earlier answers clamped, raised this to 99.9–100%.
- **The learned rule carries over to larger rooms without retraining.** Trained in 8×8 rooms, the chain plus the wet planner reached the goal in all 2,000 + 2,000 + 1,000 problems in unseen 8×8, 16×16 and 32×32 rooms (20 rooms per size), on essentially shortest paths.
- **MLPs do as well.** An MLP chain with about the same number of parameters (7,308 vs 7,602) and an MLP over all 81 joint outcomes also solved every problem. Only a single MLP with independent outputs dropped a few (997/1,000 at 32×32). By the rule fixed before the runs, the p-bit chain **ties**.
- **This task does not show a need for sampling.** Exact training (K=0) and training with real Gibbs sampling (K=100) give the same results, because each answer has only 3 options. Where sampling might matter (random outcomes, too many outcomes to list) was tried as a follow-up, and the p-bit network lost to ordinary networks (see "Follow-up").
- **Latest (Follow-up 3, 2026-12-08):** in a Windy-Gridworld-style environment with up to about 250 successor states per step, a network of p-bit-inspired stochastic binary units also performs action selection, sets a per-state temperature from its own estimated uncertainty (adaptive annealing), and stops by itself under a stopping rule. Its success rates were broadly comparable to value iteration on the same learned transition table: all 9 held-out map-size combinations were within ±3 percentage points; in the development maps 8 of 9 were no more than 3 points below (one was 3.3 below, and two were more than 3 above, which we do not read as better). The pre-set main criterion was not met, because in some 16×16 maps the network stopped by itself in fewer than 90% of problems. The median number of synchronous update steps before stopping did not grow from 16×16 to 32×32, but the work per step grows with the map. Everything is simulated on a CPU, where it is slower than value iteration; no speed or energy advantage is shown ([Follow-up 3](#follow-up-3-action-selection-inside-the-p-bit-network-with-per-state-adaptive-annealing-and-a-self-stopping-rule-2026-12-07-to-12-08)).

**Try it in 5 minutes** (CPU only, NumPy only):

```bash
git clone https://github.com/mst-design2020/pbit-local-world-model.git && cd pbit-local-world-model
pip install numpy
python summarize_fair.py                                   # the main table from the saved results (seconds)
cd code && python check_formulas.py                        # checks the code against the formulas below (about 30 seconds)
OMP_NUM_THREADS=1 python fair_run.py 1 8 ../outf           # reruns room seed 1, 8x8, every method (a few minutes)
```

Tested with Python 3.13 and NumPy 2.5. Colab notebooks with the same code are in `colab/`.

## Background: p-bits and the AKANE Architecture

**What a p-bit is.** A p-bit $s_i \in \lbrace 0, 1 \rbrace$ is a bit that is 1 with a probability set by its input:

$$
P(s_i = 1) = \sigma(I_i), \qquad I_i = \sum_j J_{ij} s_j + b_i, \qquad \sigma(z) = \frac{1}{1 + e^{-z}} .
$$

If connected p-bits keep updating one after another this way, the network visits each state $s$ with probability $p(s) \propto e^{-E(s)}$, where $E(s) = -\sum_{i<j} J_{ij} s_i s_j - \sum_i b_i s_i$. This is Gibbs sampling of a Boltzmann machine, done by physics instead of by a program. Proposed and built p-bits use, for example, stochastic magnetic tunnel junctions (Camsari et al., Phys. Rev. X 2017; Borders et al., Nature 2019). A p-bit is only 0 or 1 at any moment, but its average over time is an in-between value, such as 0.7, which can stand for "70% likely". In this repository the p-bits are simulated in software.

**The AKANE Architecture (a concept, not a finished system).**

![AKANE Architecture design sketch. The part tested here is circled in red.](figures/akane_architecture_en.png)

- **The language model is only the mouth.** A small LLM takes the request and puts the answer into words. Easy questions are answered at once.
- **A p-bit network is the head.** The same network is meant to play four roles, changing only which units are held fixed (clamped): *learn* (from the difference between clamped and free statistics), *predict* (clamp the present and let the rest fluctuate), *plan* (clamp the goal) and *doubt* (the time average of the fluctuation is a probability; if the head keeps doubting, the request goes back to be handled again).
- **The GPU is the eyes and translator.** It turns video frames and words into 0/1 states for the head and turns the head's answers back into a form the mouth can use.
- The idea of a fast reactive mode plus a slower mode that plans with a world model follows LeCun's 2022 proposal ("A Path Towards Autonomous Machine Intelligence"); what is new in the concept is doing the slow mode with p-bits.

**Where this experiment sits.** Only the head, only *learn*, *predict* and *plan*, in a small 2D toy world, in software. The world model is a p-bit (Boltzmann) network trained with the clamped-minus-free rule; prediction is the time average of its fluctuations; planning clamps the goal and lets a second set of p-bits (one per state) get "wet" outward from it. The key question in the sketch, "can this part learn?", is answered here only for this toy world. Eyes, mouth and real p-bit hardware are not part of this experiment.

## Terms used here

| Term | Meaning in this repository |
|---|---|
| p-bit | A probabilistic bit that flips between 0 and 1 at random, with a bias set by its input. Here it is only simulated in software (Gibbs sampling of a Boltzmann machine); no hardware was used |
| Conditional RBM | A restricted Boltzmann machine whose energy also depends on fixed (clamped) input units $c$ |
| Chain | Four small conditional RBMs that answer the four outcome groups one after another, each with the earlier answers clamped |
| K=0, K=100 | How the free phase of learning is averaged: exactly (K=0) or over 100 Gibbs sweeps (K=100) |
| Table | The learned model's probabilities for every (state, action) of a room, used by the planner |
| Wet planner | Planning by letting "wetness" spread from the goal at random (Bernoulli); a state's distance is the round in which it first gets wet, averaged over 32 copies |
| *check*, *wet* | With (*check*) or without (*wet*) overwriting the table when an observed move differs from the prediction |
| MLP | A standard feed-forward neural network (ReLU, Adam), the comparison |
| Tie | The difference did not meet the rule fixed before the runs; it is not a win |

## What was done

**The world.** A grid room with walls and obstacles. Each time step the ball moves at most one cell in x and then at most one cell in y. It keeps its velocity (−1, 0 or +1 per axis), so over several steps it slides until it hits something, and a push changes the velocity by one. Rooms are generated at random from a seed. Because the ball moves at most one cell in x and at most one cell in y per step, it always stays inside the 3×3 neighbourhood, so the 3×3 view, the velocity and the action fully determine the next step.

![A test room and what the network is shown](figures/room_view_en.png)

**Learning side: a local, action-conditioned world model.**
- Input: the 3×3 wall view around the ball, its velocity and the action. The position in the room is *not* given, so the same learned rule can be used in any room.
- Output: what happens next, as four groups of three choices (dx, dy, next vx, next vy), relative to the ball.
- Model: a chain of four small conditional Boltzmann machines (conditional RBMs, 64 hidden units each). Each answers one group, with the earlier answers clamped as extra input.
- **The answering order is not fixed by hand.** 20% of the training data is held out, and the order is chosen greedily: at each step, the group that the next net predicts best on the held-out data comes next. In every run dx came first (in the p-bit chain followed by vx), which matches the world moving the ball in x first. This is an order chosen by held-out accuracy, and it differs between kinds of network; it is not a discovery of causal structure.
- Training: contrastive ("clamped minus free") statistics with Adam. The free side is averaged over time instead of using a single 0/1 sample (the "in-between values"). Two versions:
  - K=0: the hidden units are summed out analytically and the 3 possible outcomes are listed, so the free-phase expectation is computed exactly (no sampling error during training);
  - K=100: an average over 100 Gibbs sweeps (close to CD-100). The answer units are real samples; for the hidden units, the average is taken over their firing probabilities (sigmoid) given each sample, not over their 0/1 states.
  - With either training, prediction (building the table) runs 200 Gibbs sweeps and averages, over the sweeps, the probability of each answer given the current hidden state (first 20 sweeps dropped).

![The chain of four small conditional RBMs](figures/chain_en.png)

**Planning side: stochastic wavefront planning.** The learned model is asked about every (state, action) of the room, and its answers are turned into a table. To do this the planner is given the 3×3 view at every cell, that is, the room's wall layout. The network does not learn or store a map, but the planner uses one. Starting from the goal, states become "wet" at random (Bernoulli) if a learned move leads into a wet state. The time at which a state first gets wet, averaged over 32 independent copies, serves as its distance to the goal. The ball takes the move that leads to the state that got wet earliest.

![Wetness spreading from the goal and the path taken](figures/wet_path_en.png)
- *check* version: if what actually happens differs from the prediction, the observed move overwrites the table and wetting is redone.
- *wet* version: no such correction.

**Comparison** (same inputs, same data, same planner):
- *MLP chain*: the same chain built from MLPs (64 hidden ReLU units each), with the answering order chosen the same way;
- *MLP-81*: one MLP (128 hidden) choosing among all 4×3 = 81 joint outcomes at once;
- *MLP*: one MLP (128 hidden) with four independent 3-way outputs;
- *BFS*: shortest-path search on the p-bit chain's table instead of wetting.

**Data.** 4 practice rooms of 8×8, 20,000 random steps each. Test: room seeds 1–20 for every size, with 100 start–goal pairs per room for 8×8 and 16×16, and 50 for 32×32. Problems in the same room are correlated, so per-room figures are also given.

## Results

Rooms never seen in training, no retraining, totals over room seeds 1–20, *check* version (`python summarize_fair.py` prints these from `results/fair`):

| method | 8×8 | 16×16 | 32×32 | one-step accuracy | parameters |
|---|---|---|---|---|---|
| p-bit chain (K=0) | 2000/2000 | 2000/2000 | 1000/1000 | 99.92–100% | 7,602 |
| MLP chain | 2000/2000 | 2000/2000 | 1000/1000 | 99.54–100% | 7,308 |
| MLP-81 | 2000/2000 | 2000/2000 | 1000/1000 | 100% | 13,137 |
| MLP | 2000/2000 | 1998/2000 | 997/1000 | 98.10–99.96% | 4,236 |
| BFS on the p-bit table | 2000/2000 | 2000/2000 | 1000/1000 | – | – |

- **One-step accuracy**: share of all (state, action) pairs of a test room where the most likely joint answer gets all four groups right; range over rooms.
- **Per room**: only the MLP falls below 100% in any room (lowest room 99% at 16×16, 98% at 32×32); every other method is at 100% in every room.
- **Path length**: successful paths are essentially shortest for every method (steps ÷ true shortest = 1.000; MLP 1.006–1.027). The wet planner and BFS do not differ.
- **Without the check**: only the MLP drops (8×8 99.60%, 16×16 98.35%, 32×32 97.30%); all others stay at 100%.
- **Answering order**: in all 20 runs the p-bit chain put dx then vx first and the y groups after (the order of the two y groups varies). The MLP chain chose dx, dy, vx, vy in all 20 runs. The order depends on the kind of network.
- **Time** (one CPU core, per room): training takes about 88 s for the p-bit chain (it also trains the candidate nets used to choose the order), 23 s for the MLP chain, 10 s for MLP-81 and 6 s for the MLP. Building the p-bit table takes 16 s (8×8), 93 s (16×16) and about 500 s (32×32) because of the 200 Gibbs sweeps. Parameter counts are matched; compute is not.
- **K=100.** Training with 100 real Gibbs sweeps (`results/chain3`, room seeds 1–5) also solved every problem at every size.
- **Planner ceiling.** With the true transition table, the planner solves all problems. Every failure of earlier versions came from prediction errors, not from the planner.

**How we got here, including what did not work** (room seeds 1–5; all in `results/` and `plans/PLAN_S3.md`, Japanese):

| step | *check* success 8×8 / 16×16 / 32×32 |
|---|---|
| one conditional RBM for all four groups | 93.0 / 91.6 / 86.8% (MLP 99.0 / 98.0 / 96.0%) |
| chain of small nets, K=20, 1 practice room | 98.4 / 94.6 / 92.8% |
| chain, K=0, 4 practice rooms × 20k steps | 100 / 100 / 100% |
| chain, K=100, same data | 100 / 100 / 100% |

The errors of the single network were almost all in the y groups (11–12% wrong, vs 0.2–0.8% in x). In this world y depends on whether the ball could move in x, so y is a nested condition. Several other changes did not help and are recorded in the plan:
- relearning while moving;
- weight decay;
- larger networks;
- more practice rooms for the single network.

## How to judge these results

- **Criterion fixed before the runs** (`plans/PLAN_S3.md`): if the p-bit chain is within 1 point of the MLP chain and MLP-81 on the per-room mean, the result is called a **tie**, never a win. The result is a tie.
- Same data for every method: all networks in a run are trained on exactly the same data.

## What is and is not shown

**Shown** (under the rule fixed before the runs)
- A chain of small conditional RBMs, trained with contrastive statistics, learns the local movement rule of this world from random play (99.9–100% of single steps), where a single conditional RBM does not (about 88–91%).
- The learned rule plus the wet planner solves every test problem in unseen rooms of 8×8, 16×16 and 32×32 (20 rooms per size), without retraining.
- MLPs with about the same number of parameters, trained on the same data, do the same: a tie.

**Not shown**
- That the p-bit network is better than an MLP, or that sampling is needed for this task.
- Anything about speed or energy: no p-bit hardware was used.
- That the method works in worlds with random outcomes, many objects, or raw observations.
- That the planner scales: it lists every state of the room.

**Limitations**

- A small 2D toy world, deterministic and easy: the strong methods all sit at 99–100%. The 3×3 wall view is given to the network as input; a real system would need an encoder (an "eye") that learns such features from raw observations.
- **Transfer to larger rooms follows largely from the design.** The input is local and has no position, so the same rule applies in any room size; a CNN or a lookup table over the same inputs would transfer in the same way. What the experiment shows is that this rule can be learned well enough by a p-bit network. The single conditional RBM could not learn it (about 88–91% per step), but the chain could.
- **This task does not need p-bits.** Each answer has only 3 options, so the exact computation (K=0) and real sampling (K=100) give the same results. The strengths of sampling would only matter where outcomes are uncertain or too many to list. We tried this as a follow-up; see "Follow-up" below (it lost to ordinary networks).
- The planner uses the room's wall layout (see above) and lists every state of the room. This does not scale to large real-world state spaces. Planning on learned codes, without a full table, is future work.
- **No real p-bit hardware was used.** Everything is a software simulation, so nothing is claimed about speed or energy.
- Training data is random play in small rooms. Twenty room seeds per size; problems in the same room are correlated.

## Follow-up: it lost to the ordinary networks (2026-12-07)

The external review suggested two next steps: a world with random outcomes, and several objects that move together. We tried both in the same maze. **Under the criteria fixed before the runs, the p-bit network lost to ordinary networks.** All pre-set criteria and every setting tried on the development room are in `plans/PLAN_S4.md` and `plans/PLAN_S5_tama.md` (Japanese).

**What was done**
- The network shape changed. The 3×3 view is clamped. All other groups (current velocity, action, displacement, next velocity) are modelled together by one Boltzmann network, with hidden units and lateral couplings between groups. At each training step a random subset of groups is clamped (the multi-prediction idea of Goodfellow et al. 2013), so the same network can be asked forward and backward questions.
- Stage 1: the deterministic maze. Stage 2: pushes fail 25% of the time. Stage 3: three balls receive the same action, and a hidden "floor state" makes them slip together. In stage 3 the true distributions are computed exactly from the world's rules.
- Baselines: one MLP per question type, and one masked MLP that sees which groups are clamped (trained with the same random masks). In stage 3 the masked MLP is also used autoregressively, one group at a time, as in order-agnostic NADE (Uria et al. 2014).

**Results** (rooms 1–3; error = total variation distance from the true distribution, lower is better)

| Setting | p-bit network | masked MLP | other MLP |
|---|---|---|---|
| Stage 1, forward accuracy | 84–90% | 97% | per-question 100% |
| Stage 1, backward (previous velocity) accuracy | 85–91% | 85–95% | per-question 93–94% |
| Stage 2, forward error (with replica exchange) | 0.13–0.14 | 0.21–0.23 | per-question 0.03 |
| Stage 3, no other ball clamped | 0.33–0.37 | 0.61–0.62 (product) | one group at a time 0.26–0.27 |
| Stage 3, one ball clamped | 0.25 | 0.41 | 0.19–0.20 |
| Stage 3, two balls clamped | 0.13–0.14 | 0.22–0.23 | 0.10–0.12 |

(Stage 3 p-bit numbers use 1000 sweeps; with 200 sweeps they were 0.39–0.43 / 0.27–0.29 / 0.14–0.16.)

**What we learned**
- One p-bit network answered forward, backward and partly clamped questions. It also learned that the balls slip together, so it beat the masked MLP used as a product of per-group probabilities.
- In accuracy it lost both to per-question MLPs and to the masked MLP used one group at a time.
- At answer time, the sampler got stuck in wrong combinations. Two changes fixed this. The first starts every free group from equal probabilities and refines the probabilities (mean-field style) before sampling. The second runs several copies at different temperatures and swaps them (replica exchange). Both were added after seeing the first results.
- The remaining gap is in what the network learned. On the development room, it did not shrink with any change to training: more sampling steps, starting the training chains from the middle, other learning rates, pseudo-likelihood (Besag 1975), or twice the data. With twice the data, only the p-bit network got worse.
- Nothing is claimed about speed or energy; no p-bit hardware was used.

Code `code/followup/`, results `results/followup/`, logs `logs/followup/`, Colab `colab/s4_s5_colab.ipynb`.

## Follow-up 2: an MLP learns the transitions, p-bits only plan (backward sampling from the goal) (2026-12-07)

In the follow-up above, the p-bit network lost to MLPs when it had to learn by itself. So the roles were split. **An MLP learns the transition probabilities. The p-bits do not learn; they use the MLP's predicted probabilities as they are and only plan, by spreading reachability backward from the goal.** This is the AKANE split of "learning on the GPU, inference on p-bits", tried in a small separate setup; it does not test the whole architecture. Pre-set criteria and development settings are in `plans/PLAN_A.md` and `plans/PLAN_S7_tama2.md` (Japanese).

**What was done**
- Environment: the 8×8 maze where a push fails (slips) 25% of the time (stage 2 above). Deadline H = L + δ, where L is the shortest number of steps without slipping and δ is the slack (main: 1; secondary: 3). Not reaching the goal cell within H steps counts as failure.
- Planner (wetness p-bits): one binary unit per state (position × velocity). The goal units are clamped to 1. At each spreading step all units are updated synchronously; each unit becomes 1 with probability equal to the summed MLP-predicted probability of moving to a state that is currently 1 ("wet"). After k steps, the fraction of 1s estimates the probability of arriving within k steps. Independent copies (samples) run side by side (N = 32; 128 in Result 2). The couplings are directed (next state → current state), so this is not a Boltzmann machine with symmetric couplings. The p-bits are simulated in software; no hardware was used.
- Baselines (all use the same MLP predictions, except the third, which uses the true transitions):
  1. MLP + CEM: action sequences of 10 steps, 200 candidates × 6 iterations, replanned every step. This is open-loop planning.
  2. MLP + value iteration: V_k(s) = max_a Σ_s' P(s'|s,a) V_{k-1}(s') with goal states at 1, computed exactly and used as a closed-loop policy.
  3. True transitions + value iteration: a reference upper bound.

**Result 1: planning success** (8×8 rooms 1–5, 50 problems × 20 slip sequences each. All methods see the same problems and the same environment random numbers; planner random numbers are separate. Ranges are min–max over the five rooms.)

| Deadline | p-bit | MLP + CEM | MLP + value iteration | true transitions + value iteration |
|---|---|---|---|---|
| H = L+1 | 0.63–0.76 | 0.41–0.52 | 0.62–0.78 | 0.64–0.77 |
| H = L+3 | 0.85–0.92 | 0.76–0.81 | 0.86–0.93 | 0.89–0.94 |

- Under the pre-set criteria, p-bit planning is "better" than CEM (20–25 points in all five rooms) and "tied" with value iteration (within 3 points in all five rooms; a pre-set tolerance, not a statistical equivalence test). In 16×16 rooms (no retraining), one of four comparisons (2 rooms × 2 deadlines) with value iteration differed by 3.9 points. Per-room numbers are in `results/followup2/`.
- The gap to CEM is the gap between a closed-loop policy (p-bits, value iteration) and open-loop planning (CEM); with slipping, closed-loop is expected to win. Fair baselines would be closed-loop sampling planners on the same model (RTDP, MCTS, ...), which were not run. Value iteration on the same predictions reaches the same success rate, **so these results show no advantage specific to p-bits.**

**Result 2: estimating the chance of arriving (the copy average)** (a fix added after seeing Result 1)
- The first version was over-optimistic: it estimated 0.82–0.90, while the actual rate was 0.63–0.76. Each copy picked its best action after seeing its own random outcomes, and a unit that became 1 stayed 1. This is optimism from choosing in hindsight, the same form as in determinization in hindsight (Yoon et al. 2008) and the maximization bias of Q-learning (van Hasselt 2010).
- Fix: each state's action is chosen once from the copy average, and all copies use it. The 0/1 states are redrawn at every step. The same copies are used both to choose actions and to estimate, so a small optimism can remain. Copies were raised from 32 to 128.
- Check: the estimate was compared with the success rate of actual runs that use separate random numbers (20 per problem). The criteria for the fixed version were set after choosing the number of copies on room 0 and before running rooms 1–5: mean estimate within 0.05 of the actual rate in every room, per-problem error no more than 0.02 worse than value iteration, and success within 3 points of value iteration.
- Result (rooms 1–5): the mean estimate differed from the actual rate by 0.006–0.041; per-problem error was 0.076–0.116 (value iteration 0.077–0.110). Success rates did not change.

**Result 3: two balls with a stochastic common disturbance ("wind"), stopped at the development stage**
- Environment: two balls in a 6×6 room receive the same action. At every step they share a hidden floor state (a slippery day 30% of the time, when a push fails 80% of the time; 5% otherwise). In addition, 20% of the time a push in one of four directions acts on the whole room, and each ball moves one cell that way with probability 0.5. All of these are redrawn every step, so the two balls' moves are correlated. The goal is to have the two balls on their two target cells at the same time.
- Model: the MLP is used autoregressively (predict ball 1, then ball 2 given ball 1's outcome), which represents the correlated joint transition P(s1', s2' | s1, s2, a).
- Question: when there are many joint outcomes, does sampling (drawing from the summed probabilities) become cheaper than value iteration, which sums over all of them? This was not expected to hold in advance.
- Development room (10 problems × 20 sequences): keeping outcomes in order of probability up to 99% of the mass and renormalizing, a standard trick, cut the outcomes per state and action from about 206 to about 17. The count used is the number of probability-term lookups over 16 spreading steps: p-bits 183 million, value iteration with the trick 91 million, full value iteration 1.12 billion. Sorting for the trick, MLP calls and wall-clock time were not counted. The p-bits were also 5–8 points lower in success (0.21 vs 0.30 at H = L+1). The pre-set criteria (within 3 points, at most one tenth of the terms) could not be met, so no main run was made.

**What we learned**
- Using the MLP's predictions without learning anything, the p-bit backward sampling planned about as well as value iteration in this 8×8 setting, and estimated the chance of arriving about as well. The estimate became accurate only once actions were chosen from the copy average and the 0/1 states were redrawn every step.
- At this size we found no advantage over deterministic exact computation (value iteration). Whether sampling gains in worlds with many more outcomes, or real p-bit hardware gains in speed or energy, remains to be tested. Speed and energy were not measured.
- One unit per state does not scale to three or more balls: in the development room, 29 free cells × 9 velocities = 261 states per ball, so about 18 million states for three balls.

**Related work**: spreading values backward from the goal: Moore & Atkeson 1993 (prioritized sweeping); stochastic shortest paths: Bertsekas & Tsitsiklis 1991. Planning by sampling instead of summing all outcomes: Kearns et al. 2002 (sparse sampling), RTDP (Barto et al. 1995), UCT (Kocsis & Szepesvári 2006). CEM planning on a learned model: PETS (Chua et al. 2018). Optimism from choosing in hindsight: Yoon, Fern, Givan & Kambhampati 2008 ("Probabilistic Planning via Determinization in Hindsight", AAAI). p-bits: Camsari et al. 2017; Kaiser & Datta 2021.

Code `code/followup2/` (`plan_a.py` for the slipping maze, `tama2.py` for two balls), results `results/followup2/`, logs `logs/followup2/`. The Result 1 runs used the code before the estimate fix (`wet_pbit2`) was added. The current code runs the fixed version alongside, which changes how random numbers are used, so the same seed gives slightly different numbers.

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
- In 16×16 maps up to 27% of problems did not stop by themselves before the cap (all problems stopped in 32×32). The cause is not known. Two candidates: states far from the goal start with $m$ near 0, so states the reach probability has not yet reached look stable, and the stopping rule cannot tell them from converged states; and in 16×16 there are only $K=16$ rollouts, so the estimate in (b) is noisy and the agreement test passes less often.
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

Code `code/followup3/` (`s9.py` environment and sampling planner, `s10.py` shared-schedule network, `s11.py` per-state adaptive annealing, `energy.py`, `make_figures_fu3.py`), results `results/followup3/` (`settle_uniform_*` Experiment 2, `uniform_sweep_*` step sweep, `adaptive_first_*` first adaptive version, `s11_fix_*` maps 1–3, `s11_hold_*` maps 4–6, `before_walker_fix/` the same before the bug fix), logs `logs/followup3/`. File and function names still contain words such as wet, walker and room for historical reasons; they refer to the binary p-bits $w$, rollouts and maps.

## How the computation works

These formulas describe what the code computes. `code/check_formulas.py` checks the code against them (end of this section).

**Symbols.**

| Symbol | Meaning |
|---|---|
| $s=(x,y,v_x,v_y)$, $a$ | State (position and velocity, $v \in \lbrace -1,0,1 \rbrace$) and action (5 pushes: none, ±x, ±y) |
| $c$ | Clamped input of one small net: the 3×3 wall view (9), the velocity (6, one-hot per axis), the action (5, one-hot), and the one-hot answers of the groups answered before it (3 each) |
| $g \in \lbrace dx, dy, v_x', v_y' \rbrace$ | The four outcome groups, each with 3 values |
| $y$ | One-hot answer of one group (3 units, exactly one is 1) |
| $h$ | Hidden units of one small net (64, each 0 or 1) |
| $W_c, W_y, B, b_y, b_h$ | Weights and biases of one small net |
| $o_1,\dots,o_4$ | The answering order (a permutation of the four groups) |
| $\sigma$, $\mathrm{softplus}$ | $\sigma(z)=1/(1+e^{-z})$, $\mathrm{softplus}(z)=\log(1+e^{z})$ |
| $P(s'\mid s,a)$ | The table: the learned probability of moving from $s$ to $s'$ |
| $w_k^{(r)}(s)$ | Whether state $s$ is wet after round $k$ in copy $r$ (0 or 1) |
| $D(s)$ | The first round in which $s$ got wet, averaged over $R=32$ copies |

**One small net (conditional RBM).**

$$
E(y,h;c) = - c^\top W_c h  -  y^\top W_y h  -  b_h^\top h  -  c^\top B y  -  b_y^\top y,
\qquad p(y,h\mid c) \propto e^{-E(y,h;c)}
$$

Summing out $h$ gives

$$
p(y\mid c) = \mathrm{softmax}_y\Big( c^\top B y + b_y^\top y + \sum_{j} \mathrm{softplus}\big((c^\top W_c + y^\top W_y + b_h)_j\big) \Big).
$$

**Learning (contrastive, "clamped minus free").** For each parameter $\theta$, with a mini-batch of 100 and Adam (step size 0.003),

$$
\Delta\theta  \propto  \Big\langle -\tfrac{\partial E}{\partial \theta} \Big\rangle_{y = y_{\text{data}},  h \sim p(h\mid y,c)}  -  \Big\langle -\tfrac{\partial E}{\partial \theta} \Big\rangle_{(y,h) \sim p(y,h\mid c)} .
$$

The first term uses $\mathbb E[h \mid y_{\text{data}}, c] = \sigma(c^\top W_c + y_{\text{data}}^\top W_y + b_h)$.
- **K=0:** the free term is computed exactly from $p(y\mid c)$ above and $\mathbb E[h\mid y,c]$ for each of the 3 values of $y$. This equals the exact gradient of $\log p(y_{\text{data}}\mid c)$.
- **K=100:** starting from $y_{\text{data}}$, 100 Gibbs sweeps ($h \sim p(h\mid y,c)$, then $`y \sim p(y\mid h,c)`$); the free term averages over the sweeps, using the sampled $y$ and $\sigma(\cdot)$ for $h$.

**Prediction (in-between values).** After 20 burn-in sweeps, over the next 180 sweeps $t$,

$$
\hat p(y\mid c) = \frac{1}{180}\sum_{t} p(y\mid h_t, c), \qquad p(y\mid h,c) = \mathrm{softmax}_y\big(h^\top W_y^\top y + c^\top B y + b_y^\top y\big).
$$

**Chain.** The $k$-th net answers group $o_k$ with the answers of $o_1,\dots,o_{k-1}$ clamped as extra input:

$$
P(dx, dy, v_x', v_y' \mid s, a) = \prod_{k=1}^{4} \hat p_k\big(y_{o_k} \mid c,  y_{o_1}, \dots, y_{o_{k-1}}\big).
$$

The order is chosen greedily: for each remaining group a net is trained on 80% of the data, and the group whose net is most accurate on the other 20% comes next.

**Table.** For every state and action of the test room, the 81 joint outcomes give 81 next states $s'$. Outcomes that would leave the room's outer border get probability 0 and the rest are renormalised. This, and asking about every cell, uses the room's layout.

**Wet planner.** Copy $r$ starts with only goal states wet ($w_0^{(r)}(s)=1$ if $s$ is at the goal). For $k = 1, 2, \dots, 3n+1$, every dry state becomes wet with probability

$$
\Pr\big[w_k^{(r)}(s)=1\big] = \max_a \sum_{s'} P(s'\mid s,a)  w_{k-1}^{(r)}(s'),
$$

and $D(s)$ is the round of first wetting, averaged over the $R=32$ copies ($3n+2$ if never wet). Wetting stops 3 rounds after the current state is wet in every copy. The ball then takes

$$
a^* = \arg\min_a \sum_{s'} P(s'\mid s,a)  D(s')
$$

(ties broken at random). In the *check* version, if the observed next state differs from the most likely predicted one, the table entry for $(s,a)$ is replaced by the observed move and $D$ is recomputed from the new state. With a deterministic table, $D(s)$ is exactly the number of steps to the goal (backward breadth-first search); with a probabilistic table it is a sampled first-passage time.

**Comparisons.** MLP chain: the same chain and order selection with MLPs (one hidden layer of 64 ReLU units, softmax output, cross-entropy, Adam 0.001, 30 epochs). MLP-81: one MLP (128 hidden) with a softmax over the 81 joint outcomes. MLP: one MLP (128 hidden) with four independent 3-way softmax outputs, multiplied together. BFS: breadth-first search on the most likely next state of the p-bit chain's table, with the same *check* rule.

**Formulas and code.**

| Formula | Code |
|---|---|
| $E$, $p(y\mid c)$, learning (K=0 and K>0) | `SmallRBM.grad` in `code/chain.py` (`K == 0` branch is the exact version) |
| Prediction $\hat p(y\mid c)$ | `SmallRBM.predict` in `code/chain.py` |
| Order selection | `Chain.fit` in `code/chain.py` |
| Chain product, 81 outcomes | `Chain.joint` in `code/chain.py` |
| Table and renormalisation | `BigRoom.sparse_table_joint` in `code/big.py` |
| Wetting, $D(s)$ | `wet_map` in `code/big.py` |
| $a^*$ and the *check* rule | `run_wet` in `code/big.py` |
| MLP chain, MLP-81, BFS | `train_mlp`, `run_bfs` in `code/fair_run.py` |
| Room and its rules | `BigRoom.step` in `code/big.py` |

**What comes from prior work and what is our own design.**

| Part | Borrowed idea (source) | Our own choices |
|---|---|---|
| Conditional RBM for dynamics | Taylor, Hinton & Roweis 2006 | One-hot 3-way answer units; inputs are the local view, velocity and action, not past frames |
| Contrastive learning | Boltzmann machine learning (Ackley, Hinton & Sejnowski 1985); contrastive divergence (Hinton 2002) | The exact free phase for 3-way answers (K=0); hidden units averaged as probabilities (K=100) |
| Answering outputs one after another | Classifier chains (Read et al. 2009); autoregressive factorisation (MADE, Germain et al. 2015) | The chain built from conditional RBMs; the order chosen greedily on held-out data |
| Local rule shared across positions | Learning to Simulate (2020); Growing Neural Cellular Automata (2020); Schema Networks (2017) | Training in 8×8 rooms and planning in 16×16 and 32×32 rooms without retraining |
| Spreading from the goal | Breadth-first search; value iteration; prioritized sweeping (Moore & Atkeson 1993) | Bernoulli wetting with the max over actions; first-wet time averaged over copies as the distance; early stop |
| Correcting the model while acting | Dyna (Sutton 1990) | Overwrite one table entry and re-wet (*check*) |
| Decision rule | – | Within 1 point of the MLP chain and MLP-81 on the per-room mean is a tie (fixed before the runs) |

**Checking the code against these formulas.** `cd code; python check_formulas.py` (about 30 seconds on one CPU core). Result:
- the K=0 gradient equals the exact gradient of $\log p(y\mid c)$ computed by listing every hidden state (difference $3\times10^{-10}$);
- the K=100 gradient averaged over 300 runs approaches it (difference 0.002);
- the Gibbs time average approaches the exact $p(y\mid c)$ (difference 0.002, 20,000 sweeps);
- `Chain.joint` sums to 1 and matches the exact product of conditionals (difference 0.002);
- with a deterministic table, the wet planner's $D(s)$ equals the backward breadth-first-search distance exactly.

## Related work and what is different

- **Local rules, zero-shot transfer and planning (closest):** Schema Networks (Kansky et al., ICML 2017, arXiv:1706.04317). It learns local causal rules and carries planning to new layouts without retraining. Its rules are learned as logic factors, not with a Boltzmann machine, and it plans by inference over the factor graph.
- **Learning local rules that generalize to larger worlds:** Learning to Simulate (Sanchez-Gonzalez et al., 2020, arXiv:2002.09405) and Growing Neural Cellular Automata (Mordvintsev et al., 2020), which learn a shared update from a 3×3 neighbourhood. Both use neural networks.
- **Planning inside a network by spreading from the goal on a grid:** Value Iteration Networks (Tamar et al., NeurIPS 2016, arXiv:1602.02867), which run value iteration with local convolutions in grid mazes.
- **Local prediction learning that leads to planning:** Stöckl, Yang & Maass, "Local prediction-learning in high-dimensional spaces enables neural networks to plan", Nature Communications (2024), doi:10.1038/s41467-024-46586-0.
- **Recent, close in spirit (found after publishing):**
  - Etcheverry et al., "Reasoning with Neural Cellular Automata" (arXiv:2609.36126, 2026): neural cellular automata with strictly local, asynchronous and stochastic updates solve large mazes and generalize to larger grids; stochastic perturbation in training helps that generalization.
  - Kong et al., "Learning to Plan from Random Exploration" (arXiv:2609.38383, 2026): from random-walk exploration, a conditional energy-based model scores progress toward the goal and a separate local dynamics model predicts action outcomes, then the agent replans each step.

  Both are neural networks; neither learns action-conditioned dynamics with a (p-bit) Boltzmann machine.
- **Answering outputs one after another:** classifier chains (Read et al., 2009) and MADE (Germain et al., ICML 2015). Our chain is a classifier chain made of conditional RBMs, with the order chosen on held-out data.
- **Conditional RBMs for dynamics:** Taylor, Hinton & Roweis 2006. A generative model used for Dyna-style planning: Faulkner & Precup 2018 (arXiv:1805.10129, a deep belief network over features).
- **Planning by spreading from the goal:** prioritized sweeping (Moore & Atkeson 1993) and planning as inference (Attias 2003; Toussaint 2009). The wet planner computes finite-horizon reachability on the learned transitions as a Bernoulli-sampled wavefront. It is related to Bellman-style backward recursion, but it is not the same algorithm as standard value iteration or prioritized sweeping.
- **p-bit hardware training Boltzmann machines:**
  - Niazi et al., Nature Electronics 2024 (arXiv:2303.10728), 4,264 p-bits;
  - in-situ learning, arXiv:2102.05137 and arXiv:2504.14070;
  - denoising thermodynamic models, "An efficient probabilistic hardware architecture for diffusion-like models" (arXiv:2510.23972).

  These learn data distributions, not action-conditioned dynamics used for planning.
- **Online world-model adaptation:** JEPA-TTT (arXiv:2610.00722) and AdaJEPA (arXiv:2606.32026), both neural.
- **Position features in shared models:** CoordConv (arXiv:1807.03247).

The parts are old. As far as we searched, we did not find the same combination: a p-bit-style Boltzmann world model (trained with the clamped-minus-free rule: exactly in the main runs, with sampling (K=100) giving the same results) whose predictions are time averages of its fluctuations, with the answering order chosen by the network itself, transferred zero-shot to larger rooms and planned with stochastic wavefronts. The survey notes are in `plans/` (Japanese).

## Hand-set numbers

There are no hand-written movement rules and no lists of answers. The following numbers were chosen by hand during development (on separate development rooms, before the final runs) and then kept fixed:

| setting | value |
|---|---|
| view radius | 1 (3×3) |
| hidden units | 64 per small net |
| training epochs | 20 |
| step size | 0.003 (Adam) |
| held-out share for choosing the order | 20% |
| sweeps for the prediction table | 200 (first 20 dropped) |
| wetting copies | 32 |
| wetting rounds | 3n+1 |
| step limit per problem | 4n |
| MLP | 128 hidden units (64 in the MLP chain), 30 epochs, step size 0.001 (Adam) |

## Reproduce

```bash
pip install numpy
python summarize_fair.py            # main table above from the saved results (seconds)
python summarize.py                 # earlier steps (room seeds 1-5)
cd code
OMP_NUM_THREADS=1 python fair_run.py 1 8 ../outf     # fair comparison, room seed 1, 8x8: a few minutes on one CPU core
OMP_NUM_THREADS=1 python big_chain2.py 1 8 ../out    # K=0, room seed 1, 8x8: about 2.5 minutes on one CPU core
OMP_NUM_THREADS=1 python big_chain3.py 1 0 ../out3 100  # K=100: train only (about 30 minutes), then
OMP_NUM_THREADS=1 python big_chain3.py 1 8 ../out3 100  # test in 8x8 (use 16 or 32 for larger rooms)
```

The first command reproduces `results/chain2/seed1_n8.json` exactly; this was checked with the same seed. `OMP_NUM_THREADS=1` matters, because NumPy becomes very slow without it when several runs share a machine.

Tested with Python 3.13 and NumPy 2.5.

The same code runs in Google Colab (`colab/s3_nb_fair.ipynb` for the fair comparison; `colab/s3_nb_chain.ipynb` for the chain, choose K=0 or K=100 in the first cell).

| folder | contents |
|---|---|
| `code/` | `e22_core.py` (room and helpers), `local_rbm.py` (single conditional RBM), `chain.py` (chain of small nets), `big.py` (rooms of any size, wet planner), `fair_run.py` (fair comparison), `check_formulas.py` (checks the code against the formulas), `make_figures.py` (draws the figures from a real run: room seed 1, 16×16), one script per run |
| `figures/` | the figures in this README (English and Japanese) |
| `results/` | one JSON per room seed and size: `big` (single net), `chain` (K=20), `chain2` (K=0), `chain3` (K=100), `true` (true table), `s3` (earlier same-room test), `fair` (fair comparison, room seeds 1–20) |
| `logs/` | console output of each run |
| `plans/` | the plan written before each run and the results added after it (Japanese) |

Author: Masaya Kato (M.S.T. Design, Saiki, Oita, Japan) https://mst-design.jp/ · ORCID https://orcid.org/0009-0001-6803-654X

License: MIT
