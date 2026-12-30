# Request for critical review: a research map for "physical" p-bit world models (2026-12-30)

Author: Masaya Kato (independent researcher). Prepared with Claude. The same text goes separately to ChatGPT, Gemini, Grok and a separate Claude instance. You will not see the others' answers in this round.

**Please be critical. No praise is needed. Look for holes, missing prior work, and places where the answer is built into the design. Give one recommendation, not a list of options. Please answer in English, in under 600 words.**

## 1. Background (what has been done)

Repository: https://github.com/mst-design2020/pbit-local-world-model (main). Report on the latest line: `report/dw/report.md`.

Long-term aim: an energy-based network sampled by p-bits (Gibbs sampling of a Boltzmann-machine-type network) acts as the world model and planner; a small language model only handles language. The author's original motivation (spring 2026, after LeCun's JEPA): "if we want to teach physics to AI, the chip should run on physics too."

Past results, briefly:
1. Language side (Nov 2026): the p-bit part was never needed; deterministic BP or retrieval did as well.
2. Maze world model (Dec 2026): a small p-bit network learned a ball's movement in a maze and planned with it. It tied an MLP. On a slippery (stochastic) maze, its learning hit a wall and lost to per-query MLPs.
3. Changing grid (late Dec 2026, five OSF pre-registrations): route choice on a grid whose congestion follows Glauber dynamics at rate ρ; a warm-started Gibbs sampler tracks the belief. More sweeps per day improve prediction but worsen greedy regret (Q1); using a short block of the chain helps when change is slow (EX1), but independent noise of matched size does about as well; tuning the averaging window from the agent's own data gives about 4% (EX2/T1/T2a).
4. Every comparison so far counted operations on a CPU, where the physical strengths of p-bits (speed, low energy per flip, free randomness, asynchronous updates, natural relaxation) earn nothing. The author's view: "we are not competing on the p-bit's own ground."

## 2. The new research map (four experiments, one question each, run in order; stop if a stop rule fires)

We separate quantities that earlier work mixed: the **flip rate** of each p-bit (inverse correlation time), the **temperature** (how random each flip is), the **readout window** (how long we time-average p-bit states to get the in-between value), the **learning rate** of couplings J, and the **rate of change of the world** ρ. In simulation only ratios of rates mean anything; physical time appears only when mapped to device numbers.

World (for P1–P3): a particle with a continuous position moving on a smooth energy landscape with walls, with thermal noise and no inertia (overdamped Langevin). The landscape drifts slowly (tilts, valleys move) at rate ρ. Physically impossible predictions (passing through walls, jumps) can be counted exactly.

Chip: binary p-bits with pairwise couplings, updated asynchronously in continuous time (independent clocks per unit), running continuously (no daily restart), with observations entering directly as biases. Its energy is defined on (current state, next state) pairs, as in a conditional Boltzmann machine.

- **P1 (rate ratio, gate).** Give the chip the closest binary-coupling approximation to the world's landscape (not the same equation). Vary only the chip's flip rate, across a wide range, crossed with ρ. Question: is performance (log loss of prediction, decision quality) governed by the ratio of flip rate to ρ, rather than by either alone? Controls: independent noise of matched size; a chip given deliberately wrong couplings. Stop rule 1: performance is flat in flip rate over what a CPU can reach within the decision deadline → write "fast fluctuation does not help track this world" and stop. Stop rule 2: a ratio-only model predicts performance no better than rate-only or ρ-only models → the ratio hypothesis is not supported.
- **P2 (balancing three knobs).** The chip sets its own flip rate, temperature and readout window from its own state, using the energy of the observed state (surprise) as the signal; no fixed constants (any unavoidable one is listed and shown before running). Questions: does tuning all three beat tuning one? does it re-adjust when ρ itself changes mid-run? does any knob stick to a bound or cancel another? Per-unit rates vs one global rate at equal total flips. Baselines: best fixed ratio chosen in hindsight, factored filter, discounted counting with self-tuned discount. Stop rules: three-knob tuning ties one-knob tuning; standard methods tie or win → claim reduced to "implementable in physics, no algorithmic gain."
- **P3 (learning the landscape).** J learned slowly, fields fast (the author's spring design). Measure similarity of the chip's landscape to the world's (KL of stationary distributions and of transition distributions, separately), the rate of physically impossible predictions, and whether a free-energy score (energy difference ΔE combined with the entropy of the chip's fluctuations ΔS) flags bad predictions better than one-shot confidence or entropy alone. Baseline: an MLP / standard model on the same data. Stop rule: free energy is no better than entropy alone.
- **P4 (heat and power).** Theory: lower bounds on dissipated work (Still et al. 2012: non-predictive information; Tkachenko 2025: KL between successive thermal states and speed) as a function of landscape similarity and rate ratio. Hardware: map to wall-clock time and energy using published sMTJ / FPGA / CPU / GPU numbers, as a three-level sensitivity analysis, never as the main claim.

What P1–P3 can show is only whether a physics-oriented design works compared with standard designs; whether p-bits win is only addressed in P4.

## 3. Our own concerns and planned fixes (please attack these)

1. "The answer is built in": if world and chip run the same equation, the chip is a copy of the world. Fix: continuous-position world vs binary chip; wrong-coupling control; P3 tests whether learning closes the gap.
2. p-bits relax reversibly and have no momentum; real objects have inertia. Fix: restrict P1–P3 to overdamped worlds; inertia later, possibly via lifted non-reversible chains (Tartero, Shiratani & Krauth 2026; Eberle & Lörler 2024).
3. Matching where the particle tends to be is not matching how it moves. Fix: energy on (now, next) pairs; measure stationary and transition similarity separately.
4. A CPU running the same equation gives the same answer. Fix: claims limited as above.

## 4. Closest prior work we found (please add what we missed)

- Kipelkin 2026 (arXiv:2611.39011): memristive synapses; continual-learning accuracy is governed by the ratio of synaptic memory time to input drift time, best near 1. Closest to our "ratio" idea, but about synaptic retention, not sampler fluctuation, and not self-tuned.
- Stern et al. 2021 (arXiv:2112.11399): physical learning faster than relaxation (learning/relaxation ratio).
- Sidi El Valli & Kent 2025 (arXiv:2509.13458): MTJ fluctuation rate tunable over two orders of magnitude (29 ns to 2.3 µs).
- p-bit / physical in-situ learning, all on stationary data: Kaiser et al. 2021; Niazi et al. 2024; Singh et al. 2024; Wanless et al. 2026 (2611.14782, 2612.36427); Koenders et al. 2024; Wang & Deng 2026 (2609.15439); equilibrium propagation on Ising / oscillator machines (Gower 2025; Fan et al. 2026; Zhang 2026, 2612.42037); Kungl et al. 2019 (BrainScaleS).
- Changing environments: Kashimata et al. 2025 (2506.16924, Ising machine bandit); Xin et al. 2026 (2609.17577, Langevin tracking of moving targets); Choi, Wang & Wolfer 2026 (factored filter).
- Energy landscapes of physics: Torlai & Melko 2016; Boltzmann generators (Noé 2019); Hamiltonian NNs (Greydanus 2019); PH-Dreamer 2026 (2605.18303); energy-based world models (Gladstone 2024; GeoWorld 2026); Feng et al. 2026 (2611.14744, learned p-bit Hamiltonians).
- Hallucination / uncertainty: Hansen & Wang 2026 (2606.27326, world-model hallucination); semantic entropy (Farquhar 2024); energy-based OOD (Liu 2020); Fields et al. 2025 (2512.09152, temperature tuning in EBMs); Süleymanoğlu 2026 (2603.02525, endogenous temperature in RBM training).
- Brain: neural sampling (Fiser 2010; Buesing 2011; Berkes 2011; still debated, Haefner et al. 2024); hierarchy of intrinsic timescales (Murray 2014); volatility-dependent learning rate (Behrens 2007); unexpected uncertainty and norepinephrine (Yu & Dayan 2005; Aston-Jones & Cohen 2005); free-energy principle and its critiques (Biehl, Pollock & Kanai 2021).

Gap as we see it: a continuously running p-bit network that tracks a drifting physical world through observation biases, sets its own flip rate, temperature and readout window from its own energy to match the world's rate, learns a landscape resembling the world's, and is evaluated on prediction, decisions, impossible predictions, and theoretical dissipation. We found no paper doing this, but our search is not exhaustive.

Constraints set by the author: no hard-coded lists or per-case exceptions; budgets and thresholds set by the network from its own state, not fixed; use time-averaged (in-between) values, not only 0/1; pre-register on OSF before evaluation; no overclaiming.

## 5. Questions

1. What important prior work is missing, especially on matching a sampler's fluctuation rate to the rate of change of the world, and on making a p-bit network's energy landscape resemble a physical world?
2. Is P1 a meaningful first experiment? What exact result should make us stop?
3. Are our fixes for the four concerns sufficient? Where else is the answer built into the design?
4. For "performance is governed by a ratio", which ratio, in which units, makes the hypothesis well-posed and falsifiable?
5. In P3, is a free-energy score (ΔE with ΔS) meaningfully different from entropy alone, or is it a relabelling?
6. Which standard baselines are mandatory so that a reviewer would take the results seriously?
7. Honestly, will this line produce anything of value to other researchers (device designers, ML, neuroscience), even if P1 comes out negative? If not, what single change would make it valuable?
