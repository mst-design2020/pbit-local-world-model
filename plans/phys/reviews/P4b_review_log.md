# P4b review log

## v1 (1f72acecf)
Separate Claude: revise first, 13 changes: (1) mapping holds only for a latched, Poisson-clocked heat-bath cell;
(2) add digital ASIC p-bit / PF per attempt to the eligible set; (3) minimum digital precision, RNG per bit, Poisson
draw; (4) same real-time rule for both sides or declare offline, fix ASIC clock and static rule; (5) halt/hold during
the critical path, snapshot latch; (6) write-back: all 16 bits unless latched, parallel vs serial, permutation routing;
(7)-(8) gate per draw, exponential gaps; (9) R_E as ratio of totals per draw; (10) exact-filter matrix traffic and
tolerance; (11) marginal estimate on both sides; (12) scope of the claim; (13) new ranges entries.
Rough check by the reviewer: H propagation about 1-400 nJ/obs vs digital PF about 1-4 nJ/obs at the P4a per-update
range, so the comparator and timing rules decide.
-> v2: all 13 taken; time made a reported quantity (offline comparison on both sides), gate dropped.

## v2 (abdf075d9)
Separate Claude: revise first, 9 changes: (1) cell kernel not exact at finite tau/tau_c (memory tau_c/(tau+tau_c),
bias settling) -> explicit model and accuracy run on a fixed grid; (2) tau = 3 tau_c favours H on energy, not a
"lowering" secondary; (3) D1 precision as a number with a fixed-point accuracy run; (4) D2 = same kernel; (5) RNG unit
is per sample incl. LUT, Poisson method fixed; (6) engine count ill-posed -> fixed; (7) halt-window static energy,
snapshot interconnect, no dead fraction; (8) exact filter word width, loose-tolerance procedure; (9) denominator per
draw, new range entries. Rough check: H about 25 nJ-7 uJ/obs vs D1/D2 a few nJ/obs; R_E above 1 likely.
Gemini: revise first: (a) per-cell rate unit (checked: H1 per-site rate is k0, so k0 = 1/tau is right; units stated
explicitly in v3); P4a calibration failure was about tail probabilities, rail range a device assumption; H-side halt
energy, neighbour fan-out, index broadcast; D2 overhead bundling; exact table resident vs streamed; latency note in
the below-1 branch; section 9 wording.
ChatGPT: could not open the pinned raw files; v3 sent as text.
-> v3: all taken.
