# Consultation: T2 sketch v0.1 (2026-12-30). Please review as a critical researcher.

## Background (all preregistered on OSF, simulation only)
- World: 8x8 grid, 112 edges, each edge binary congested/free with an Ising prior (J=1.2). The world evolves by Glauber dynamics at rate rho per day (rho in {0.001,0.002,0.003,0.01,0.03,0.05,0.1,0.3}), T=1000 days. The agent picks a route each day (greedy shortest path on posterior mean), observes noisy costs only on chosen edges: y = t0*(1+a*x) + N(0,s), a=0.5, s=1.0.
- Belief: warm-started Gibbs chain (1024 sweeps/day). Prediction step = independent per-edge refresh toward prior marginal q with gamma = exp(-rho) ("speed" of the world).
- Decision: mean of a random block of b sweeps (smaller b = more Monte Carlo noise = implicit exploration).
- Q1 (osf.io/4keba): more sweeps improve next-day prediction log loss, but not regret.
- EX1 (osf.io/g4q6c): short blocks b make the sampler's own Monte Carlo error act as exploration; regret ratio 0.62 vs b=1024.
- EX2 (osf.io/fw8h2): rule D_A chooses b daily from an EWMA cue of route change; vs best fixed b*=64: G=0.959 [0.938,0.982] (~4% gain). A per-rho table of best b (uses true rho) gives 0.903.
- T1 (osf.io/fk82v): if the prediction step uses a fixed wrong rho_hat=0.0151 (geometric mean of the range), D_A loses to b*: 1.046 [1.033,1.059]. With true rho the EX2 gain replicates (0.949).

## T2 question
Can the agent estimate rho online from its own noisy observations (or keep a posterior over rho) and recover the gain from adapting the amount of sampler fluctuation (b)?

## T2a design (sketch)
- Same world/obs/T/8 rho as EX2/T1; new seeds.
- Estimator: per-edge 2-state HMM forward likelihood over all observations of that edge (states hidden; Gaussian emissions; transition over gap D: stay with prob gamma^D, else redraw from prior marginal q, same approximation as the belief). Sum log-likelihoods across edges over a log-rho grid (built from the rho range), log-uniform prior. Day-1 estimate = grid geometric mean = 0.0151 (links to T1). Expected bias: with J>0 and the independent-refresh approximation, rho_hat likely biased low; measure in stage 0 and decide calibration before registering.
- Prediction uses posterior E[gamma]; table lookup uses posterior median of log rho.
- Arms (common random numbers): E-tab (main), E-b* (main comparator), E-pred/T-tab (decomposition), S-tab (one posterior sample of rho per day; descriptive), T-tab and T-b* (true-rho references).
- Primary: G = geometric mean over 8 rho of seed-mean regret ratio E-tab / E-b*, paired seed bootstrap, two-sided 95%.
- Stage 0 (selection seeds, N=48, not used for judgement): 0a estimator trial (bias/variance trajectory); 0b deliberate misspecification of rho by k in {1/4,1/2,2,4} for both prediction and table, to find how accurate the estimator must be.
- Limitation: evaluation rho equal the table's grid points (favourable; EX2 showed ~9% worse at new rho).
- Compute: 6 arms x 8 rho x 192 seeds = 9216 runs (~1.5 h).

## Scale question (researcher's hypothesis: the ~5% gain grows with world size)
- Plan: first measure the 16x16 ceiling gain T-tab/T-b* (true rho), re-selecting b* and the table on 16x16 selection seeds. If it grows, run the estimated version. Preregister log G16 - log G8 as estimand; 12x12 if feasible. Record co-varying factors (route length, observed fraction per day).

## Questions for you
1. Is T2a the right next step given prior work (change-point TS, SMC bandits with unknown dynamics parameters, discounted TS, Predictive Sampling)? What is genuinely new here, if anything?
2. Estimator: is the per-edge HMM likelihood with independent refresh sound? Better alternatives within the same compute?
3. Arms and primary: is E-tab/E-b* the right primary? Anything missing or redundant?
4. Stage 0 and the scale plan: problems?
5. Verdict: "proceed to plan v1" / "fix first" (list fixes) / "stop".
Please answer concisely (under 500 words).
