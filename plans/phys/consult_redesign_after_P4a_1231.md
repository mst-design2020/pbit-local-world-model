# Consultation: redesigning the observation update after P4a (2026-12-31)

## Where we are
P1d (64 free-running members + 16 forward samples each, correction pulse of 3 tau_obs of member time at each
observation) reached Delta/G 0.095 on a 32-state 1-D world. P4a (RESULT_P4a_1231.md) costed it: R_E 4.7e4, timing
ratio 11.9 vs bound 0.1. Two causes:
1. The world is small: an exact filter costs ~4.6k ops per observation.
2. Our update: the pulse uses pair energies that differ by up to 30, so rates reach e^15 x the base rate;
   uniformization then needs 6.6 million attempts per observation, and the needed move probabilities (1e-13)
   are outside what the bias circuit can set (about 2.4e-5 ... 1 - 2.4e-5 within the rails).
A bigger world alone would likely fail again at cause 2. So the update itself must be redesigned, under two hardware
limits stated up front: (a) every rate at most r_max x the free rate (r_max fixed before any run), (b) every move
probability within the circuit's range.

## Prior work found
- Progressive correction / tempering: introduce the likelihood in small steps (Oudjane & Musso 2000; Daum & Huang
  particle flow; Newton-flow particle filters arXiv 2509.00182, likelihood introduced by homotopy over artificial time).
- Feedback particle filter (Yang, Mehta, Meyn arXiv 1302.6563; multivariable 1303.1205): no weights, no resampling;
  each particle gets a control (gain x innovation) continuously. Its gain needs a Poisson equation; finite-state
  versions exist in that line of work (to check).
- Neural particle filter (Kutschireiter et al. 2017, arXiv 1508.06818): weightless particles with an observation-driven
  drift, a neural analogue of the same idea.
- Our own P1b: weak or longer pulses alone were worse (they erased the prediction). P1c/P1d: holding the previous state
  and using pair energies fixed that, at the cost of steep pulses.

## Options (one knob each)
A. Rate-limited spread update: split the observation's log-likelihood into K equal slices and apply them over the gap
   (or over a fixed fraction of it), each slice clipped so that limits (a) and (b) hold. Knob: K (or the spread time).
   Question: what accuracy is lost when the update must respect r_max, and is there a K that keeps Delta/G <= 0.1?
B. Feedback-type control: continuous bias on each member proportional to the innovation, gain estimated from the
   members themselves (no weights). Bigger change; prior work exists mainly for continuous states.
C. Change the world first (2-D or many objects), keep the P1d update. Expected to fail at cause 2 (not recommended first).
D. Binary encoding (5 devices per member) to cut devices: affects device count, not the attempt count; later.

## Proposal
Next experiment P1e = option A on the same 32-state world (so accuracy is comparable with P1d and the exact bound is
available), with limits (a) and (b) built in. Gate before any costing: Delta/G <= 0.1 with N <= 64 and m <= 16 under
the limits. If it passes, cost it with the frozen P4a machinery and then move to a bigger world (P4b). If it fails,
try option B as a separate plan.

Questions to reviewers: (1) Is A the right first move, or should B or C come first? (2) How should r_max be chosen
without hard-coding (from the device range of P4a, e.g. the bias-circuit probability floor)? (3) Any closer prior work
on rate-limited or hardware-constrained sampling-based filters, especially on p-bits / sMTJs?
