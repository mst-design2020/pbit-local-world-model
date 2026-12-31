# Consultation (2026-12-31): should we start P2 now?

Repository: github.com/mst-design2020/pbit-local-world-model, branch claude/project-thread-iy9i0n. Please answer in Japanese, briefly. Be critical; we prefer a clear "no" over a polite "yes".

## Where the project stands

The research map (fixed on 12-30, one question and one knob per experiment; an experiment does not start if an earlier stop rule fires):
- P1: does tracking error depend on the ratio of sampler mixing time to world change time? (knob: speed only)
- P2: can the sampler set its own flip speed, temperature and averaging length from its own surprise (energy of the observed state), with no fixed values, and does this beat (a) tuning one knob only, (b) a fixed ratio, (c) standard adaptive methods? Stop 3: three knobs together are no better than one. Stop 4: ties or loses to standard methods, so the claim drops to "buildable with physical parts, nothing new as a method".
- P3: learn the landscape while tracking (J slow, h fast), use ΔE and ΔS to flag implausible predictions.
- P4: heat and power.

What happened:
- P1 pilot (12-30): stop S1 fired. Adding observations as a bias with no prediction step was worse than the prior (Δ/G median 3–9).
- P1b: an ensemble of chips with a short observation pulse was biased (0.41 at N = 64). P1c: correcting while remembering the prediction cut the bias, but the readout failed (0.17).
- P1d (`plans/phys/RESULT_P1d_1231.md`): restarting m free-running "probe" chains from each member's latched state passes the gate narrowly. Δ/G 0.095 [0.073, 0.105] at N = 64 members, m = 16, on 62% of landscapes. About 1,100 chains, or 512 members without probes. Probes are ideal draws from the model generator.
- All three reviewers then advised running a P4 cost estimate before P2.
- P4a (`RESULT_P4a_1231.md`): the physical correction needed very steep pulses; modelled energy was 47,000 times that of the exact filter, so we changed the world.
- H1 (osf.io/87w5x): on a 4×4 Glauber Ising field observed at 4 sites, a particle filter with N = 128 passes, and the mean-field and 2×2 block filters do not.
- P4b (osf.io/3ymfd): a hybrid in which sMTJ cells do the propagation and weighting and resampling stay digital. Median modelled energy is 22 times the cheapest digital particle filter, so there is no energy advantage on this world. About 89% of the cost is cell static power times run time.
- P5 stage 0 (today, not registered, `plans/phys/p5/RESULT_P5s0_1231.md`): with a voltage tilt and a pulsed read, the probability-generating step can cost a few times less than an RNG plus comparator, if the device is fast (tens of ns or less). That step is only 1.5% of an all-digital update with 16 couplings, and less with more couplings. No route to a large energy advantage was found.
- Under the map's rules, P2 has not started because the energy estimate (P4b) found no advantage. P1 itself passed via P1d.

## The author's question

"Should we go to P2?" He sees this as a research programme, not a single result. His original question was whether physical parts could learn a moving world from fewer samples, time or energy.

## My (Claude's) view, for you to criticise

Go to P2, but only as a method study, with three conditions:
1. No energy claim. P2 is about whether a sampler can self-tune speed, temperature and window from surprise. The answer would apply equally to a digital p-bit (FPGA) or a CPU sampler.
2. Fix strong baselines first. Surprise-driven adaptation of learning rate and forgetting already exists:
   - Behrens et al. 2007;
   - Nassar et al. 2010;
   - Bayesian online changepoint detection (Adams & MacKay 2007);
   - adaptive forgetting factors;
   - SMC with adaptive tempering and adaptive MCMC step sizes.
   P2 is only worth doing if it can at least tie these at equal compute, and say what is different.
3. Stop rules set in advance. P1d passed narrowly (38% of landscapes above ε), so if P2's base configuration does not reproduce P1d's level, stop.

Open choices: which world (the P1 32-cell landscape world, or the H1 4×4 Ising field where we have registered baselines), and whether "speed" is a meaningful knob once the hardware argument is gone. On a CPU, "speed" is just the number of sweeps per observation.

## Questions

1. Should P2 start now, or not? If not, what should come first, or instead?
2. If the energy argument is gone, is P2 still a question worth a preregistered experiment? Is it new compared with the adaptive-SMC and surprise-driven learning-rate literature? Please name the closest prior work you know, with identifiers, and say if you are unsure it exists.
3. Which world, and which baselines at equal compute?
4. What stop rule would make a negative result informative rather than a waste?
5. Is there a better next step than P2? For example:
   - time-to-solution rather than energy;
   - area and cost;
   - probability resolution;
   - P3 directly;
   - writing up and pausing.
