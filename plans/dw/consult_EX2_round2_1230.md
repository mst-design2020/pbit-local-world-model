Round 2. Three reviewers (independent Claude, ChatGPT, Gemini) answered the EX2 consultation. Here is the synthesis. Please say for each numbered point "agree" or "disagree + why", and add anything critical that is missing. Reply in Japanese with standard research terms. Be brief.

## Where all three agree
- Interpretation: H1 supported (G 0.959 [0.938, 0.982]) but small, below the 5% SESOI, not robust across rho (0.03 and 0.05 worse), primary promoted post hoc (post-selection confirmation), winner's-curse shrinkage. The belief uses the true rho, so D_A = "recovers ~41% [20, 62] of an implementable rho-indexed table's gain without rho in the rule"; the cue may be a proxy for rho; no compute or hardware claim.
- Next experiment = transfer to a world where rho is unknown to the belief, with the frozen D_A unchanged, no selection stage, new seeds, primary G as in EX2, success criteria fixed before running.
- Drop C (online adaptation) and D (post hoc cue search). 16x16 only as A1 (frozen rule), after the transfer test. Hardware (F) later.

## Proposed synthesis (please check)
1. Design of the transfer test (T1), static misspecification first:
   - True rho in {8 values as EX2}; belief prediction for ALL arms uses one fixed preregistered rho-hat = 0.0145 (geometric mean of the rho grid, chosen without data).
   - Arms (all with the same rho-hat belief): D_A frozen; b*=64; D_A-restd (same rule, standardisation constants re-estimated on days 31..(31+w) of the same run, w preregistered); G1024; Gw.
   - Reference arms with the TRUE-rho belief on the same seeds: D_A and b*=64. This decomposes the effect into belief misspecification vs control rule (2x2: belief true/hat x rule D_A/b*).
   - Descriptive reference: true-rho table (oracle in this setting, not a fair competitor).
   - Primary: G_hat = geometric mean over rho of D_A/b* under the rho-hat belief, two-sided 95% paired bootstrap, same decision rule as EX2. Secondary/descriptive: D_A-restd/b*, the 2x2 interaction, per-rho ratios with intervals, cue z-shift, b time series, prediction error.
   - N from the EX2 evaluation spread, cap 192. Cost about 7 arms x 8 rho x N.
2. Piecewise-changing rho (dynamic misspecification) is a separate, later registration (T2), not mixed into T1, so a failure in T1 is interpretable.
3. Estimate-then-lookup arm (online rho estimate, then table) is the real competitor; include in T2, not T1 (T1 stays a pure transfer test).
4. Write-up (E): start the draft now (Q1 and EX1 as the core, EX2 as a smaller, carefully qualified result); publish after T1 so EX2 can be reported with the transfer result, whichever way it goes.
5. Variable compute (B): after T1 and T2. Gemini argues the regret-compute frontier has the wider scope; we agree it is important, but it changes several factors at once and should follow once the control rule is understood.

## Questions
- Is the 2x2 decomposition (belief true/hat x rule D_A/b*) the right minimal design, or is it over-built?
- Is rho-hat = geometric mean of the grid a defensible preregistered choice? Should there be a second rho-hat (e.g. a deliberately wrong one at the slow or fast end)?
- Anything that would make T1 uninterpretable if it fails?
