# Thompson sampling with Ising-type posteriors on a road network: exact and approximate p-bit-compatible samplers under equal operation budgets

Masaya Kato (independent researcher, M.S.T. Design, Saiki, Oita, Japan; ORCID 0009-0001-6803-654X)

Technical report, December 2026

Code, plans and raw results: `code/ts/`, `plans/ts/`, `results/ts/` in https://github.com/mst-design2020/pbit-local-world-model (MIT License).

The experiments, analysis and drafting were carried out with the assistance of an AI system (Claude, Anthropic); the author chose the questions and directions and is responsible for the content.

## Abstract

We study Thompson sampling (TS) for daily route choice on a grid road network. Each road segment is either congested or free, the congestion pattern is drawn from a ferromagnetic Ising model on the line graph of the grid, and only the travel times of the segments on the chosen route are observed (semi-bandit feedback). The posterior is again an Ising model, with the observations entering as external fields, so posterior samples can be produced by stochastic binary units of the kind used in probabilistic-bit (p-bit) hardware. We ask two questions: (i) when does a correlated posterior improve decisions over models that ignore correlation, and (ii) at an equal count of arithmetic, random-number, comparison and memory operations, how do p-bit-compatible samplers (exact monotone coupling from the past and warm-started Gibbs chains) compare with other approximations (Swendsen–Wang, sequential Monte Carlo, mean field, perturb-and-MAP)? Each stage used a dated plan with pre-specified decision criteria. Results: with weak coupling and a short horizon (J ≤ 0.8, T = 300), we found no evidence of a meaningful benefit from modelling correlation (0/8 conditions met the criterion). With strong coupling, a medium signal-to-noise ratio and 1000 days, the pre-specified criterion for a benefit was met in only two of four conditions, so the primary criterion was not met: on 16×16 grids, TS with the exact correlated posterior had 0.45–0.70 times the regret of TS with an independent model or with a calibrated hierarchical independent model, while on 8×8 grids the advantage over the independent model was inconclusive (it was significant against the hierarchical independent model). In exploratory comparisons at equal operation budgets, the exact p-bit-compatible sampler did not have lower regret than cheaper approximations, and some approximations (mean field, sequential Monte Carlo with few particles) had lower empirical regret than exact sampling. On 16×16 grids at the strongest coupling, a warm-started Gibbs chain with 16 sweeps per day had lower regret than the selected comparator within its budget (Swendsen–Wang with 4 sweeps); the pre-specified confirmatory test on new instances was passed, and the result held when the shared observation noise was replaced by independent noise per instance. A follow-up test of a single sweep per day failed its thresholds (regret 1.19 times that of exact sampling). We report all stages, including the failed ones, and the correction of an informal claim made between stages.

## 1. Motivation and scope

The author's broader project asks whether networks of stochastic binary units can carry uncertainty that is useful for acting, not only for representing beliefs. Thompson sampling is a standard way to turn a posterior into actions: draw one sample of the unknown world, then act optimally for that sample [Russo et al. 2018]. If the posterior is an Ising model, the sampling step is the kind of operation p-bit networks are designed for [Camsari et al. 2017; Aadit et al. 2022].

This note does not claim a new algorithm. TS for shortest paths and road navigation with Bayesian edge-cost models [Russo et al. 2018; Åkerblom et al. 2023], TS with Markov chain Monte Carlo (MCMC) posteriors [Mazumdar et al. 2020; Xu et al. 2022], combinatorial semi-bandit TS [Wang & Chen 2018; Perrault et al. 2020] and the risks of approximate posteriors in TS [Phan et al. 2019] are all known. What we add is a controlled comparison on one problem class: a strongly correlated discrete posterior, combinatorial actions, and samplers compared under a single operation count. We did not measure hardware energy or speed. All results are from CPU simulation.

## 2. Problem

**Network.** An n×n grid of nodes (n = 3, 8, 12, 16) with E road segments (edges); the origin and destination are opposite corners. Each edge e has a free-flow time t0_e, drawn uniformly from [1, 2] per instance, and a binary state x_e ∈ {0, 1} (1 = congested).

**Prior.** p(x) ∝ exp(Σ_e h x_e + J Σ_{(e,f)} x_e x_f), where (e, f) ranges over pairs of edges that share a node (the line graph, maximum degree 6). A uniform external field h is calibrated by bisection so that the average prior marginal over edges is 0.3 (edges on the boundary have fewer neighbours, so individual marginals differ somewhat; h < 0). We call J = 1.0 and 1.2 "strong coupling"; at J = 1.2 the fraction of congested edges across prior samples is spread over roughly 0 to 0.6. At 24×24 and J = 1.2 the estimated congested fraction jumped between roughly 0.05 and 0.6 between bisection steps. Slow mixing and possible multimodality could not be ruled out, so the calibration was unreliable and that size was not used.

**Observation.** On day t the agent picks a route; for each edge on it, it observes y_e = t0_e (1 + a x_e) + ε. Conditional on x, the noises are independent across edges and days, ε ~ N(0, σ²); in the simulation a noise matrix (days × edges) is drawn once per repetition and shared by all methods. The posterior remains an Ising model with an added field per observed edge. Signal-to-noise (SNR) settings: low, "lo" (a = 0.3, σ = 1.5); medium, "mid" (a = 0.5, σ = 1.0); high, "hi" (a = 1, σ = 0.5). In tables we write, for example, "16×16 J1.2 mid" for a 16×16 grid with J = 1.2 and medium SNR.

**Regret.** Daily regret is the true travel time of the chosen route minus that of the optimal route for the true x; we report cumulative regret over T days (T = 300 in the first stage, 1000 afterwards).

## 3. Methods compared

**P-bit-compatible samplers.** By this we mean a software implementation of single-site Gibbs (heat-bath) updates of binary units, the update rule used in p-bit systems [Camsari et al. 2017]; we do not model hardware parallelism or device behaviour. We write G16 for G-k with k = 16, SW4 for SW-k with k = 4, and SMC16k4 for SMC-M-k with M = 16 and k = 4:
- **P-CFTP** (CFTP built from the same heat-bath updates of binary units): monotone coupling from the past [Propp & Wilson 1996]. It gives exact posterior samples, and its cost per day is set by the coalescence time; there is no truncation (the window is doubled until coalescence).
- **G-k**: a Gibbs chain that is carried over from the previous day (warm start) and runs k chromatic (graph-colouring) Gibbs sweeps per day, k ∈ {1, 2, 4, 8, 16, 32, 64}. The chain starts on day 1 from independent Bernoulli(0.3) states, and that cost is counted.
- **C-k** (stage 4 only): the same, but restarted from Bernoulli(0.3) every day (no warm start).
- **GQ** (stage 4 only, descriptive): a local update with a state-dependent scan (a heuristic). On day 1 every edge is updated; afterwards the edges observed on the previous day are resampled; each edge that flips puts its unvisited neighbours in a queue; each edge is resampled at most once per day. The number of updates per day is therefore set by the chain itself. This update order depends on the state; see Section 7.

Other approximations:
- **SW-k**: warm-started Swendsen–Wang cluster updates, k sweeps per day [Swendsen & Wang 1987]. In the ±1 representation (s = 2x − 1, coupling J/4), bonds are placed between neighbouring units in the same state with probability 1 − e^{−J/2}; each cluster is then assigned a new value with probability set by the summed field of its members.
- **SMC-M-k**: sequential Monte Carlo with M ∈ {16, 64, 256} particles. The particles start from exact prior samples (P-CFTP, cost counted) and are reweighted by each day's likelihood; the effective sample size is 1/Σ w_i² with normalised weights; when it falls below M/2 the particles are resampled (systematic resampling), the weights are reset to 1/M, and each particle is moved by k ∈ {1, 4, 16} Gibbs sweeps. The sample used for the decision is one particle drawn according to the weights.
- **MF**: a sample of independent Bernoulli variables from the naive mean-field approximation. The fixed-point equations are iterated sequentially (colour order) to a tolerance of 10^-6 (at most 1000 iterations), starting on day 1 from 0.5 and afterwards from the previous day's solution (a single initialisation; multiple fixed points were not explored).
- **PM**: perturb-and-MAP with first-order (unary) logistic perturbations, solved by graph cuts [Papandreou & Yuille 2011; Kolmogorov & Zabih 2004].
- **ENS-M**: an ensemble sampling variant with field perturbations [Lu & Van Roy 2017].

Baselines:
- **EX**: exact TS by a junction tree (3×3 and 8×8).
- **IND**: TS with an independent Bernoulli model per edge, using the external field h as each edge's prior log-odds. Because h is negative and calibrated together with J, IND's prior marginal is only about 0.03–0.05, not 0.3; IND is therefore a miscalibrated independent baseline, and part of any advantage over it may come from this rather than from correlation.
- **HIND**: an independent model with a shared congestion rate θ, whose prior is the empirical distribution of the congested fraction in exact prior samples; θ is marginalised exactly over that discrete support (2000 prior samples, so θ takes at most E + 1 values; its posterior weights are updated in closed form from the observed edges). HIND keeps the overall congestion rate but no spatial correlation between edges. HIND is the calibrated independent control.
- Also GTS (correlated Gaussian conjugate TS), CUCB [Chen et al. 2013], GR (greedy on posterior marginals), MFG (greedy on mean-field marginals, stage 4) and OR (oracle).

**Operation count.** The operation count is an implementation-independent accounting proxy, not a measurement of wall-clock time, energy or hardware throughput; equal counts do not imply equal cost on any particular architecture. Multiply-adds, random numbers, comparisons, exp/log evaluations and memory reads/writes are counted separately and summed with unit weight. Reading neighbour states counts as memory access. Union-find operations in SW are counted by the number of pointer traversals actually performed. The cost of prior samples is included in the operation count of the methods that use them. Route computation (Dijkstra), which is the same for all methods, is not counted; posterior field updates and initialisation are counted. One heat-bath update of a unit with d neighbours costs d multiply-adds, d + 1 memory accesses, one random number, one exp evaluation (the logistic function) and one comparison. The count was checked by hand on a 3×3 grid. For brevity we write "operations" for this count. Sensitivity analyses change the weights (Section 6.3).

**Statistics.** The unit of analysis is the problem instance (true world and free-flow times). From stage 2 on, for each instance we average regret over its repetitions, take the log ratio between two methods, and report the geometric-mean ratio with a 95% t interval over instances. Stages 1 and 1s used a different statistic, the ratio of summed regret with an instance-level cluster bootstrap (2000 resamples), which weights high-regret instances more; their numbers are therefore not directly comparable with later stages. We average repetitions before taking logs; no instance-level mean regret was zero for any TS method. Where a comparator (or the number of sweeps k of G-k) is chosen from many candidates, we use two-fold sample splitting: it is chosen on one half of the instances (odd or even index) and evaluated, fixed, on the other half; the halves are then swapped and both directions are reported. The two directions are not independent; requiring both to pass is an intersection–union test, so no multiplicity adjustment is needed in stages 3 and 4; there, each threshold is applied to the upper end of an ordinary two-sided 95% t interval. In stage 2 the sampler comparison (U3) used Bonferroni-adjusted 97.5% intervals. The model is well specified: the true world is drawn from the prior, and J and h are known to all methods. There are only two repetitions per instance from stage 2 on. Repetitions share observation noise across methods (common random numbers). The noise matrix is seeded by the repetition index only, so the same matrix is reused across instances (and stages); instances still differ in their true worlds, free-flow times and therefore routes, but they are not fully independent with respect to noise. Because this could make the t intervals over instances too narrow, we re-ran the primary conditions of stages 3 and 4 after a draft was reviewed by other AI systems (ChatGPT, Gemini) and a separate Claude instance with the noise matrix seeded by both repetition and instance (Section 6.6). An early bug left the random-number generator of the compiled samplers unseeded in stages 1 and 1s; it was fixed before stage 2 (Section 8).

## 4. Pre-run checks

- **Correctness of P-CFTP.** On 8×8 grids, marginals and pairwise covariances from P-CFTP were compared with the junction tree, on the prior and on posteriors after 50 and 300 days of observations (six checks). In one of the six (J = 1.2, prior), 3.6% of edges had |z| > 3, above the 1% threshold; the others gave 0–0.9%. A larger diagnostic (20,000 samples, two rounds) gave 0.9% in both rounds, and we judged the excess to be chance under strong correlation between edges.
- **Monotonicity and reproducibility.** Monotonicity of the heat-bath update: no violations. We also checked that each colour class is an independent set of the line graph. With seeding fixed, runs were reproducible.
- **Mixing on 16×16.** Long chains started from all-0, all-1 and random states gave a Gelman–Rubin R̂ of at most 1.02, although on the prior at J = 1.2 the chain means of the congested fraction still differed by starting state (about 0.25–0.32). At J = 1.2 on the prior, the integrated autocorrelation time of the congested fraction was about 190 sweeps for SW and about 750 sweeps for Gibbs (final check; earlier development runs gave values up to about 330 and 1230). A G16 chain therefore advances only a small fraction of one integrated autocorrelation time per day on the prior, and its successive daily samples are strongly correlated. The mean P-CFTP coalescence time was about 1000 sweeps; its 99th percentile and maximum in the check were both 4096 (no truncation).

## 5. Stages and thresholds

| Stage | Question | Conditions | Instances × reps | Fixed thresholds |
|---|---|---|---|---|
| 1 (TS1) | Does correlation help? Do p-bit samplers match exact TS? | 3×3, 8×8, 16×16; hi/lo; J 0.3/0.8; T = 300 | 12 × 30 | T1: EX/IND ≤ 0.8 and upper 95% < 1, in the 8 conditions with EX (3×3, 8×8) |
| 1s (screening) | Where does correlation help? (pilot screening of conditions) | 8×8; lo/mid; J 0.8/1.0/1.2; T = 1000 | 12 × 5 | EX/IND ≤ 0.8 and upper 95% < 1 |
| 2 (TS2) | Correlation (U1), non-inferiority of p-bit samplers to exact TS (U2), sampler comparison at equal cost (U3) | 8×8, 16×16; mid; J 1.0/1.2 | 96 × 2 (EX on 24) | U1: exact/IND ≤ 0.8, upper < 1, and exact/HIND upper < 1, in ≥ 3/4 conditions |
| 3 (TS3) | Confirm the G16 advantage from stage 2 on new instances | 16×16 J1.2 mid (12×12 descriptive) | 96 × 2 | G16 / best comparator other than G-k with operation count ≤ that of G16: upper < 0.95 in both directions of the sample split |
| 4 (TS4) | Is one sweep per day enough? | 16×16 J1.2 mid; secondary J1.0 mid, J1.2 lo, J1.2 hi | 96 × 2; 48 × 2 | V1: G1/P-CFTP upper < 1.05; V2: G1 / best comparator other than G-k (SW, SMC, MF, IND) with operation count ≤ that of G16, upper < 0.95 both directions |

Each stage used new instance seeds. The rule in every plan was to stop at the first failed primary threshold and to report later quantities only as exploratory (non-confirmatory). The stage 3 plan originally also included 24×24 at J = 1.2 as a confirmatory condition; it was dropped before the run because h could not be calibrated reliably there (Section 2), so the confirmation rests on one condition.

## 6. Results

### 6.1 When does a correlated posterior help?

**Stage 1 (T = 300, J ≤ 0.8).** T1 was met in 0/8 conditions: EX/IND ranged from 0.95 to 1.12. Exact TS, P-CFTP, one-sweep Gibbs and IND gave nearly the same regret; MF was somewhat lower at low SNR. At low SNR, the greedy policy had about half the regret of TS over 300 days. At high SNR, greedy had 5–7 times the regret of TS. Because observations reveal the chosen edges directly, inferring unobserved edges through correlation added little in this regime.

**Stage 1s (8×8, T = 1000).** All six screened conditions met the criterion. EX/IND was 0.77 (lo J0.8, CI 0.66–0.995), 0.60 (lo J1.0), 0.52 (lo J1.2), 0.78 (mid J0.8), 0.68 (mid J1.0) and 0.31 (mid J1.2). These results were used only for pilot screening of conditions. The intervals are unadjusted and the conditions were chosen after inspecting the results, so these values are optimistic and not confirmatory.

**Stage 2 (new instances 301–396).** U1 passed in 2/4 conditions and therefore failed.

| Condition | exact / IND | exact / HIND |
|---|---|---|
| 16×16 J1.0 (P-CFTP) | 0.61 [0.55, 0.67] | 0.70 [0.64, 0.75] |
| 16×16 J1.2 (P-CFTP) | 0.45 [0.37, 0.56] | 0.47 [0.41, 0.55] |
| 8×8 J1.0 (EX, 24 instances) | 0.85 [0.62, 1.18] | 0.72 [0.58, 0.89] |
| 8×8 J1.2 (EX, 24 instances) | 0.80 [0.55, 1.19] | 0.69 [0.55, 0.88] |

U2 and U3 below are therefore exploratory; U2 passed in 0/4 conditions. Descriptively, P-CFTP on all 96 instances at 8×8 gave 0.82 and 0.69 against IND and 0.82 and 0.71 against HIND. Part of the advantage over IND may reflect IND's miscalibrated prior rate (Section 3); the comparison with the calibrated HIND is the more informative one. The 8×8 effect is smaller than in stage 1s, consistent with selection in the screening stage. With exact junction-tree TS run on only 24 instances, the 8×8 comparison with IND was underpowered rather than evidence of no effect.

### 6.2 Samplers at equal operation budgets (stage 2, exploratory after U1 failed)

- Exact P-CFTP was not competitive per counted operation. SMC with few particles (M = 16–64, one move sweep) reached equal or lower regret with fewer operations in all four conditions, and mean field did so at J = 1.0 (both sizes) but performed poorly at J = 1.2 (604 on 16×16; 125 versus 72 for P-CFTP on 8×8). Exploratory U3 for P-CFTP: 0/4.
- Several approximate methods had lower empirical regret than P-CFTP in these exploratory comparisons (MF, SMC16, SMC64: 0.81–0.90 times). This does not mean that their posterior approximations were more accurate; decision quality and posterior fidelity are different objectives. One possible explanation is reduced dispersion of the posterior samples, which changes the exploration–exploitation balance; we did not measure dispersion. A related effect, regret reduced by scaling down posterior sampling noise at moderate horizons, was reported in a different combinatorial semi-bandit setting [Kakaria et al. 2026].
- On 16×16 at J = 1.2, warm-started Gibbs G16 had lower regret than the best comparator of equal or lower cost (SW4): 0.68 and 0.83 in the two directions of the sample split (Bonferroni 97.5% upper bounds 0.84 and 0.945). This exploratory result motivated stage 3.

| 16×16 J1.2 (stage 2) | geometric-mean regret | operations per day |
|---|---|---|
| G16 | 131 | 1.2 × 10^5 |
| SW4 | 175 | 9.1 × 10^4 |
| SMC16k4 | 131 | 5.9 × 10^5 |
| SMC64k1 | 113 | 1.9 × 10^6 |
| P-CFTP | 130 | 2.6 × 10^6 |
| MF | 604 | 1.2 × 10^5 |

### 6.3 Sensitivity to operation weights (stage 2)

Under a hypothetical accounting scenario in which the whole operation count of the p-bit-compatible methods (P-CFTP and G-k) is multiplied by 0.01, relative to the other methods, exploratory U3 for P-CFTP passes in 3/4 conditions; with a weight of 0.1, in 0/4. At weight 0.01 the G-k comparison falls to 0/4, mechanically: the budget of G-k shrinks below that of every comparator. Non-inferiority (U2) moved from 0/4 to 1/4 at weight 0.1 and 2/4 at 0.01. Heavier weights for random numbers and exp/log, or ignoring memory access, did not change U1, U2 or U3. These are sensitivity assumptions, not estimates of an achievable hardware speed-up.

### 6.4 Confirmation of G16 (stage 3, new instances 401–496)

On 16×16, J = 1.2, mid SNR, G16 versus the best comparator other than G-k (SW, SMC, MF, PM, ENS, IND, HIND) with operation count ≤ that of G16, selected on the other half (SW4 in both directions; among the candidates in this budget, mean field performed poorly and the SMC variants cost more): 0.67 [0.58, 0.77] and 0.60 [0.48, 0.75]. The threshold (upper < 0.95 in both directions) was met. On 12×12 (descriptive), the ratios were 0.91 [0.75, 1.10] and 0.87 [0.74, 1.03]. The confirmatory criterion was therefore met for a single condition (16×16, J = 1.2, medium SNR) only.

### 6.5 One sweep per day (stage 4, new instances 501–596; 501–548 for the secondary conditions)

After stage 3 we noted that G1 seemed close to exact sampling. That observation compared G1 on the stage 3 instances with P-CFTP on the stage 2 instances, which is not a valid comparison (Section 8). Stage 4 tested it properly.

- **V1 failed.** G1 / P-CFTP = 1.19 [1.10, 1.30]. Per-instance ratios had a median of 1.16 and a 90th percentile of 1.95; 18% of instances exceeded 1.5.
- **V2 failed.** G1 / SW4 = 0.96 [0.85, 1.09] and 0.88 [0.77, 1.00]. Note that this criterion lets the comparator cost up to as much as G16; SW4 costs about 12 times G1.
- **Secondary conditions** (G1 / P-CFTP): J1.0 mid 1.01 [0.92, 1.10] and J1.2 lo 1.04 [0.94, 1.16] are inconclusive: the intervals include both negligible differences and meaningful degradation, and non-inferiority was not established; J1.2 hi 1.61 [1.38, 1.89] is clearly worse.

Descriptive results on the primary condition (`code/ts/ts4_descriptive.py`, `results/ts/ts4_main/descriptive_ts4.txt`):
- G16 / P-CFTP = 0.98 [0.92, 1.04] at about 1/20 of the operation count (descriptive; no formal non-inferiority claim); G2 1.06 [1.00, 1.12]; G4 1.13 [1.04, 1.23].
- SMC16k16 / P-CFTP = 0.83 [0.76, 0.91], again lower regret than exact sampling.
- Warm starting reduced regret substantially: mean regret of C1 (restart) 583 versus G1 204, and C16 217 versus G16 185.
- Greedy decisions on mean-field marginals (MFG) had mean regret 2618, far worse than any TS variant. This confounds the absence of exploration with the failure of mean-field marginals at this coupling (MF itself had mean regret 1259), so it suggests, but does not isolate, a need for exploration.
- GQ had 2.5–29 times the regret of P-CFTP across conditions.

### 6.6 Sensitivity to the shared noise matrix (added after review of a draft)

The primary conditions of stages 3 and 4 were re-run on the same instances with an independent noise matrix per instance and repetition (`TS_NOISE_PER_INSTANCE=1`), with the same thresholds and selection rules. For stage 3 only the methods within the G16 budget were re-run (IND, SW1–SW8, MF; HIND, PM, ENS and SMC all cost more than G16 in the original run). This analysis was not planned before the runs.

- Stage 3: G16 / SW4 = 0.74 [0.63, 0.87] and 0.73 [0.62, 0.85] (SW4 selected in both directions). The threshold is still met.
- Stage 4: V1 G1 / P-CFTP = 1.12 [1.04, 1.22], still failed; V2 G1 / SW4 = 1.00 [0.89, 1.12] and 0.84 [0.74, 0.96], still failed. G16 / P-CFTP = 0.99 [0.92, 1.07] (descriptive).

The pass/fail outcomes did not change. The stage 3 effect is somewhat smaller than in the original run (0.67 and 0.60), so the original point estimates should be interpreted with caution.

## 7. The state-dependent-scan heuristic does not leave the posterior invariant

In a small system (3×3 grid, 12 edges, exact enumeration of the 4096 states), GQ was applied 400,000 times with a fixed set of initial edges (every third edge), from a Bernoulli(0.3) start, discarding the first 1000 states. The long-run distribution was compared with the exact posterior. The total variation distance was 0.24 and the largest marginal error 0.13; for one-sweep Gibbs they were 0.007 and 0.0005. For this particular queue-based rule, comparison with the exactly enumerated posterior indicates that the posterior is not its stationary distribution. State-dependent or adaptive scans are not invalid in general, but they require conditions that this rule does not meet (for adaptive random-scan Gibbs samplers, see Łatuszyński et al. 2013). GQ is therefore a state-dependent (queue-driven) local-update heuristic, not a valid posterior sampler. Its poor regret is consistent with this.

## 8. Errors found during the work

- **Unseeded compiled random numbers (stages 1 and 1s).** The numba-compiled samplers were not seeded, so their runs were not reproducible. Sampler correctness checks and the stage 1 conclusion (EX ≈ IND, where EX uses the junction tree with Python-side random numbers) are unaffected. Seeding was fixed for stages 2–4.
- **A first warm-start variant in stage 1** ran an extra CFTP every day, so it always cost more than P-CFTP. It was replaced by G-k and a descriptive bounding-chain (sandwiching) variant.
- **Cross-instance comparison between stages 3 and 4.** As stated in Section 6.5, an informal claim that one sweep matches exact sampling compared different instance sets. Stage 4 did not support it.

## 9. Discussion

**What the results support.** In this problem class (static world, ferromagnetic Ising prior on a grid road network, semi-bandit observations), a benefit of the correlated posterior was observed in most conditions tested with T = 1000, although the pre-specified criterion was met in only 2/4 conditions in stage 2 (in screening it was also seen at J = 0.8 and low SNR), and not with weak coupling and T = 300. Under the strong-coupling, mid-SNR conditions:
- On 16×16 grids, a warm-started chain of heat-bath updates with about 16 sweeps per day gave regret close to exact posterior sampling at about one twentieth of the operation count (descriptive, stage 4).
- On the pre-specified 16×16, J = 1.2, mid-SNR condition, the same chain had lower regret than the selected comparator (Swendsen–Wang, 4 sweeps) within its budget, and passed the pre-specified confirmatory test on new instances (stage 3). Its generality across sizes and couplings is not established. One possible reason is that strong observation fields fragment SW clusters and reduce their advantage; we did not test this.
- Warm starts reduced regret greatly at one sweep per day (583 versus 204) and modestly at 16 sweeps (217 versus 185) (descriptive, one condition). On the stage 4 primary condition, the greedy baseline (MFG) performed very poorly; this suggests that exploration was needed there, although it confounds the lack of exploration with the failure of mean-field marginals (at low SNR and short horizons in stage 1, greedy was better than TS).
- One sweep per day was too few updates, especially at high SNR, where each observation changes the posterior sharply.

**What the results do not support.**
- They do not show an advantage of p-bit hardware. All costs are counted operations on a CPU model. Only when the p-bit-compatible operation counts were hypothetically scaled by 0.01 did exact sampling become competitive.
- Exact sampling was not the best way to spend operations. Several approximations, including SMC with few particles, often did better, possibly because of reduced sample dispersion (not measured). This echoes the known gap between posterior accuracy and decision quality in TS [Phan et al. 2019].
- The experiments assume a correctly specified prior with known J and h, and a static world over 1000 days, which favours warm-started chains. Robustness to prior misspecification, changing worlds, frustrated (mixed-sign) couplings and learned couplings was not tested. Scalability to larger networks with slow mixing is not established.

**Relation to prior work.** A warm-started MCMC chain with a fixed computational budget per round is conceptually related to approximate TS based on Langevin dynamics [Mazumdar et al. 2020; Xu et al. 2022], although the state space and transition mechanisms differ substantially (continuous log-concave posteriors there). Our setting is a discrete, strongly correlated posterior. The observation that a few samples, or crude samples, can support good decisions has a long history in cognitive science [Vul et al. 2014]. We do not claim a new principle. The contribution is the controlled comparison with pre-specified decision criteria under one operation count, including its negative results.

**Next steps.** Reviews of the stage 4 plan by other AI systems (ChatGPT, Gemini) pointed to non-stationary worlds (the true congestion changes mid-run) as the most informative test of warm-started chains. Frustrated couplings, which should produce multimodal posteriors, are a second candidate.

## 10. Reproducibility

- Entry point: `code/ts/ts2run.py n snr J inst rep_from rep_to out.json [methods]`.
- Analyses: `analyze_ts2.py`, `analyze_ts3.py`, `analyze_ts4.py`, `ts4_descriptive.py`, `analyze_noise_sens.py` (Section 6.6, raw JSON in `results/ts/noise_sens/`); checks: `ts2_checks.py`, `ts4_gq_check.py`.
- Job lists and raw JSON: `results/ts/`. The plans and result notes (in Japanese), dated and fixed before each run, are in `plans/ts/`.
- Environment: Python 3 with NumPy, SciPy, numba, NetworkX. Single-threaded BLAS (`OMP_NUM_THREADS=1`).

## References

- Åkerblom, N., Chen, Y., Haghir Chehreghani, M. (2023). Online learning of energy consumption for navigation of electric vehicles. Artificial Intelligence 317, 103879. arXiv:2111.02314.
- Aadit, N. A. et al. (2022). Massively parallel probabilistic computing with sparse Ising machines. Nature Electronics 5, 460–468.
- Camsari, K. Y., Faria, R., Sutton, B. M., Datta, S. (2017). Stochastic p-bits for invertible logic. Physical Review X 7, 031014.
- Chen, W., Wang, Y., Yuan, Y. (2013). Combinatorial multi-armed bandit: general framework and applications. ICML.
- Kakaria, V., Kataria, A., Kotawala, A. (2026). Structure, not belief: correlated Thompson sampling from LLM-derived covariance in combinatorial semi-bandits. arXiv:2610.07470.
- Kolmogorov, V., Zabih, R. (2004). What energy functions can be minimized via graph cuts? IEEE TPAMI 26(2).
- Łatuszyński, K., Roberts, G. O., Rosenthal, J. S. (2013). Adaptive Gibbs samplers and related MCMC methods. Annals of Applied Probability 23(1).
- Lu, X., Van Roy, B. (2017). Ensemble sampling. NeurIPS. arXiv:1705.07347.
- Mazumdar, E., Pacchiano, A., Ma, Y., Jordan, M., Bartlett, P. (2020). On approximate Thompson sampling with Langevin algorithms. ICML, PMLR 119, 6797–6807. arXiv:2002.10002.
- Papandreou, G., Yuille, A. (2011). Perturb-and-MAP random fields. ICCV.
- Perrault, P., Boursier, E., Perchet, V., Valko, M. (2020). Statistical efficiency of Thompson sampling for combinatorial semi-bandits. NeurIPS. arXiv:2006.06613.
- Phan, M., Abbasi-Yadkori, Y., Domke, J. (2019). Thompson sampling and approximate inference. NeurIPS. arXiv:1908.04970.
- Propp, J. G., Wilson, D. B. (1996). Exact sampling with coupled Markov chains. Random Structures & Algorithms 9(1–2), 223–252.
- Russo, D., Van Roy, B., Kazerouni, A., Osband, I., Wen, Z. (2018). A tutorial on Thompson sampling. Foundations and Trends in Machine Learning 11(1). arXiv:1707.02038.
- Swendsen, R. H., Wang, J.-S. (1987). Nonuniversal critical dynamics in Monte Carlo simulations. Physical Review Letters 58, 86–88.
- Vul, E., Goodman, N., Griffiths, T. L., Tenenbaum, J. B. (2014). One and done? Optimal decisions from very few samples. Cognitive Science 38(4).
- Wang, S., Chen, W. (2018). Thompson sampling for combinatorial semi-bandits. ICML. arXiv:1803.04623.
- Xu, P., Zheng, H., Mazumdar, E., Azizzadenesheli, K., Anandkumar, A. (2022). Langevin Monte Carlo for contextual bandits. ICML, PMLR 162, 24830–24850. arXiv:2206.11254.
