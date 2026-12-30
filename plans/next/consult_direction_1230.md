# Which direction next? Request for advice (2026-12-30)

Author: Masaya Kato (independent researcher). Prepared with Claude. We are asking ChatGPT, Gemini, Grok and a separate Claude instance for independent advice. Please be critical. We want a recommendation, not a list.

## 1. Where the work stands

Repository: https://github.com/mst-design2020/pbit-local-world-model (main). Technical report: `report/dw/report.md` (also `report/dw/report.pdf`). An earlier repository, https://github.com/mst-design2020/akane-e2-experiments, holds the language-side work.

The long-term aim ("AKANE architecture") is a system where an energy-based network sampled by probabilistic bits (p-bits, i.e. Gibbs sampling of a Boltzmann-machine-type network) does the world model and planning, and a small language model only handles language. What has been done so far, in order:

1. **Language side (Nov 2026, akane-e2-experiments).** Checking a small LLM's answers from outside with dictionary chains and belief propagation (E2 to E20, "TADORI"). Result: useful in places, but the p-bit part was never needed; deterministic BP or plain retrieval did as well. This line was closed.
2. **Maze world model (early Dec 2026).** A small p-bit network learned a ball's movement in a maze and was used for planning. It matched an MLP baseline; it did not beat it. Extensions (slippery world, stopping rules, MPC) gave ties or losses against standard planners at equal operation counts.
3. **Changing grid (late Dec 2026, five OSF pre-registrations).** Daily route choice on an 8×8 grid whose congestion (Ising prior, Glauber dynamics at rate ρ) keeps changing; the belief is tracked by a warm-started Gibbs sampler.
   - Q1: more sweeps per day improve prediction (log loss 0.894) but make greedy regret worse (1.113).
   - EX1: using one random 16-sweep block of the 1024-sweep chain instead of the full mean cuts greedy regret by ~38% when change is slow (0.620), hurts when fast (1.18). Independent per-edge errors of matched size do about as well, so correlated errors are not shown to be needed.
   - EX2 / T1 / T2a: choosing the averaging window b from the agent's own data gives about 4% gains at best, and only when the belief's rate of change is right or estimated online.
   - Q2 (descriptive): on 8×8, one CPU core runs ~270 sweeps in 1 ms, which is already near the prediction plateau. A p-bit circuit would only help under very short deadlines (< ~300 µs on 8×8, a few ms on 16×16). No hardware was built.

Outside reading (a Claude instance that did not know the project read the public repos on 12-28): honest and reproducible, but (a) the advantage of p-bits has not been shown, (b) too many questions at once, (c) no human-labelled or standard benchmark, (d) the README is far too long, (e) no one-sentence finding.

## 2. The concern the author raised himself (12-26)

"A p-bit is a physical device, but the current designs do not use its physical strengths (energy, relaxation, noise)." We think one cause is that every comparison so far counted sweeps or operations on a CPU, where a p-bit's speed, low energy per flip, free randomness and asynchronous parallel updates earn nothing. Another is that every task so far was small enough for a CPU to solve well within any realistic deadline.

## 3. Closely related work found today (please add what we missed)

- Kashimata, Hamakawa, Yamasaki & Tatsumura (2025), *Real-time black-box optimization for dynamic discrete environments using embedded Ising machines*, arXiv:2506.16924. An Ising machine used as a multi-armed-bandit explorer in a changing, combinatorial environment (wireless users moving). This is the closest prior work to our changing-grid line; our framing must say what is different.
- Aadit et al. (2026), *A programmable probabilistic computer with 1,000,000 p-bits*, arXiv:2606.25313. 18 FPGAs, 10^12 updates/s; communication delay vs local update rate.
- Onizawa & Hanyu (2026), *GPU-accelerated simulated annealing based on p-bits with real-world device-variability modeling*, arXiv:2601.14476. Device timing variability can *improve* annealing.
- Extropic (2025), *An efficient probabilistic hardware architecture for diffusion-like models*, arXiv:2510.23972. All-transistor sampler; system-level estimate of ~10^4× less energy than a GPU on a simple image benchmark.
- *Pushing the boundary of quantum advantage in hard combinatorial optimization with probabilistic computers* (2025, Nat. Commun.): p-computers with adaptive parallel tempering vs a quantum annealer on 3D spin glasses (arXiv:2503.10302).
- From earlier steps: Camsari 2017; Aadit 2022 (sparse Ising machines); Kaiser & Datta 2021 review; Vul et al. 2014 (one-and-done sampling); Russell & Wefald 1991; Lieder & Griffiths 2020; Liu, Van Roy & Xu 2023 (predictive sampling); Choi, Wang & Wolfer 2026 (factored filter).

## 4. Candidate directions

**A. Physical-cost evaluation at a scale where it matters.** Keep the changing-grid task but grow it (16×16, 32×32, 64×64, or a real road graph) until a CPU/GPU cannot reach the prediction plateau within a realistic decision deadline. Compare regret under a wall-clock deadline and an energy budget, with p-bit hardware numbers taken from the literature as a 3-level sensitivity analysis, and a real GPU measurement (we already have a T4 benchmark: ~3 µs per 8×8 sweep). Risk: still an estimate, not hardware; GPU is a strong opponent at large size.

**B. Device non-idealities as a resource.** EX1 showed that the sampling error of a short chain can work as exploration. Real p-bits have offset (bias), timing variability, limited-quality random numbers and correlated noise. Model these (as in Onizawa & Hanyu 2026) inside the same task and ask whether regret degrades or improves, and whether the device's "free" noise can replace the 1024-sweep chain plus random block selection, i.e. fewer sweeps and no added randomness. Cheap (CPU only), directly about physics, builds on EX1. Risk: the honest answer may just be "small chains are noisy", which EX1 already shows; may look like a re-run of EX1.

**C. Continue the current line.** T2b (rate ρ changes over time), Thompson sampling instead of greedy, 16×16 replication of EX1/T2a. Safe; gains so far are ~4%.

**D. External benchmark.** Re-implement the setting of Kashimata et al. 2025 (or a standard non-stationary combinatorial semi-bandit) and compare our sampler-based policies with theirs and with standard bandit baselines (discounted/sliding-window CUCB, predictive sampling). Addresses the "no standard benchmark" criticism.

**E. Learn the couplings online.** The belief currently uses a hand-set J and an independent-refresh approximation of the dynamics. Learn J (slowly) and the fields (fast) on the sampler itself, Boltzmann-machine style; this was in the author's spring design ("J slow on-chip, h fast"). Risk: large scope.

**F. Return to the AKANE vision**: p-bit network as planner, small LLM as interface. Probably premature.

Constraints the author has set: no hard-coded lists or per-case exceptions; compute budgets and thresholds should be set by the network from its own state, not fixed; keep using the in-between values (time averages) of p-bits, not only 0/1; no overclaiming; pre-register before evaluation; the Mitou Advanced application (deadline 2027-03-24) is not the deciding factor right now.

## 5. Our current view (please challenge it)

We lean toward **A with B folded in**: the one-sentence question would be "On a changing combinatorial task that is too large for a CPU to sample to convergence before each decision, does a fast, noisy physical sampler give lower regret per unit time and energy, and does its noise help or hurt?" D would be run early as the outside check of the task itself.

## 6. Questions

1. Which single direction should come next, and why? Rank at most three.
2. Is our reading of the "physics" concern right? What else would make the physical nature of p-bits matter (for example asynchronous continuous-time dynamics, natural relaxation, or something else)?
3. How different is our line from Kashimata et al. 2025? Is there room left?
4. What is the first small experiment (days, not weeks) for your top choice, and what result would make us drop it?
5. Anything in the past work that we should stop doing?

Please answer in English, in under 600 words.
