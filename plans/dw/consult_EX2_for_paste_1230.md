Please answer as a critical reviewer (sequential decision-making / approximate Bayesian inference). Reply in Japanese with standard research terms.

# Consultation: EX2 results and what to do next (2026-12-30)

Please review as a researcher in sequential decision-making / approximate Bayesian inference. Be critical. We want (1) whether the results summary is interpreted correctly and not overclaimed, and (2) advice on the next steps and their order.

## Background (one paragraph)
Line of work: greedy shortest-path decisions in a non-stationary world (8x8 grid, 112 edges, Ising prior J=1.2, edges change by Glauber dynamics at rate rho, T=1000 days, semi-bandit feedback). The belief is a warm-started Gibbs chain (1024 sweeps/day). Q1 (osf.io/4keba): more sweeps give better prediction but not better decisions. EX1 (osf.io/g4q6c): taking the greedy decision from one random 16-sweep block (Monte Carlo noise as implicit exploration) cut regret in slow worlds (0.62x vs the full mean) and raised it in fast worlds (1.18x). EX2 (osf.io/fw8h2): choose the block length b (1..1024) each day by a fixed hand-designed rule from an observable cue.

## EX2 result (preregistered, analysed once)
Full Japanese results note: plans/dw/結果_EX2評価側_1230.md; JSON: results/dw/ex2/eval_summary.json (same branch).
- N=192 seeds x 8 rho x 9 arms, 13824 runs, 0 failures, 0 dropped seeds, code identical to the frozen commit 36f746a86.
- Primary H1 (D_A: cue = EWMA of route change, log2 b = clip(5.5 + 2.5 z, 0, 10)) vs the best fixed b on selection seeds (b*=64): G = geometric mean over rho of seed-mean regret ratios = 0.959, 95% paired bootstrap [0.938, 0.982] -> supported (upper < 1). Upper bound is not below 0.95 (SESOI), so no claim of >=5% improvement.
- Per rho D_A/b*: 0.871, 0.937, 0.938, 0.997, 1.030, 1.013, 0.958, 0.941 (rho = 0.001 ... 0.3).
- Disclosed deviation: the primary was promoted from v9's secondary after power-seed results; evaluation seeds were untouched; the nominal 5% does not cover this choice. The v9 primary (fraction r of the oracle table's gain recovered) = 0.41 [0.20, 0.62], inconclusive.
- Secondaries H3-H5 (non-inferiority, margin 1.05, Holm): none shown.
- Descriptive: oracle table (knows rho) 0.903; D_C 0.945; BoB (EXP3) 0.978. Effect shrank selection 0.914 -> power 0.924 -> eval 0.959. D_A's b moves slowly (changes on 1-3% of days, lag-1 autocorr 0.98) and in the expected direction (larger b in faster worlds). The cue is damped by feedback in fast worlds (larger b -> fewer route changes).
- Same compute in every arm (b only changes how the 1024 sweeps are averaged), so no compute saving is claimed.

## Candidate next steps (not yet decided)
A. Scale replication at 16x16. A1: transfer the frozen 8x8 rule unchanged (tests generality). A2: re-select on 16x16 (tests size of the gain at scale). Earlier 8x8 -> 16x16 replications in this line showed larger effects at 16x16 (0.90 -> 0.72 in two different comparisons), but that does not imply it here.
B. Make compute itself variable: let the cue choose the number of sweeps (not just the averaging window), and measure the regret-compute trade-off. This connects to adaptive computation / test-time compute allocation and to the hardware motivation (p-bit speed, energy).
C. Remove hand tuning: an online-adapted rule (e.g. a better bandit over b, or gradient-free adaptation of m, s), since the current rule is a fixed map tuned on selection seeds.
D. Close the gap to the oracle table: better or combined cues (D_C looked better post hoc), cue feedback correction.
E. Write up: a short English report (PDF) of Q1, EX1, EX2 with the three registrations, for discoverability.
F. Hardware side: time/energy per decision on a p-bit circuit model (Verilog model exists) vs CPU/GPU at fixed deadline.

## Questions
1. Is the interpretation in the results note correct and not overclaimed? Anything we must add?
2. Which next step(s) are most valuable scientifically, and in what order? Which would you drop?
3. For the chosen step, what is the key design risk and the minimum design that answers it?
4. Is the current body of work (Q1, EX1, EX2) worth writing up now (E), or only after one more step?

## Already raised by an independent reviewer (please agree or disagree)
- The belief prediction uses the true rho (stated in the v9 plan; same as Q1 and EX1). So the rho-indexed table is implementable in this setting, and D_A loses about 6% to it. D_A should be read as recovering about 40% of the table's gain (r = 0.41 [0.20, 0.62]) without putting rho in the rule. Practical value would only be tested in worlds where rho is unknown, wrong, or changing. This caveat has been added to the results note.
- Recommended order: (1) transfer test where rho is unknown: frozen D_A unchanged, belief prediction with one fixed preregistered rho-hat (about 0.015, the geometric mean of the grid), arms D_A, b*, G1024, Gw, table with true rho as an oracle reference, primary G as in EX2, no selection stage, about 7680 runs / 4 h; a second arm whose standardisation constants are re-estimated from the first 30 days, to separate 'rule did not transfer' from 'adaptation has no value'; an estimate-then-lookup arm (online rho-hat then table) as the real competitor if feasible. Piecewise-changing rho as a second condition. (2) Write-up started now, centred on Q1 and EX1 (EX1: 0.62x slow, 1.18x fast; matched independent noise gives the same result), finished after (1). (3) 16x16 only as A1 (frozen rule transfer). Drop C (online adaptation: BoB learned little, T=1000 is too short) and D (post hoc cue search). Postpone B (Q1 already shows few sweeps suffice in slow worlds; the regret-compute curve can come from existing Q1 data).
