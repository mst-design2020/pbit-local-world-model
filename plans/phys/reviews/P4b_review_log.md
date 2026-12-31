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
