# P1d result (2026-12-31): the gate passes narrowly; probe chains are cheaper than more members only if a probe costs less than about 0.44 of a member

Plan `plans/phys/PLAN_P1d_v1.md` v1.2 (frozen 0f5815380 after two review rounds; λ for every (N, m) and every N′ selected on landscapes 7–12, `results/phys/p1d_frozen.json`). One evaluation run on fresh landscapes 61–84 (24), primary regime 10 observations per τ_w, σ = 0.1, members C2 with fast pulse L = 3τ_obs; one analysis run (`code/phys/p1d_analyze.py`, output `results/phys/p1d_analyze_output.txt`, `p1d_summary.json`). Medians of Δ/G with landscape-bootstrap 95 % intervals and the fraction of landscapes with Δ/G ≤ ε = 0.1.

## Gate T1d (N = 64)
| m (probes per member) | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| R6, N = 64 | 0.23 [0.19, 0.29] | 0.18 [0.14, 0.22] | 0.14 [0.10, 0.17] | 0.12 [0.09, 0.16] | **0.095 [0.073, 0.105]**, 62 % of landscapes |
| R3 bound at N = 64: 0.074 | | | | | |

m* = 16, so **T1d passes, narrowly** (the interval reaches 0.105; 38 % of landscapes stay above ε). Harder check at N = 16: no m ≤ 16 reaches ε (best 0.146).

## Primary: cost against members only
| members only, N′ | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| R1 (own λ) | 0.26 | 0.17 | 0.12 | **0.092** [0.075, 0.120], 58 % | 0.079 |

Cheapest budget reaching ε: members only B_mem = 512 chains. Probes: B_probe(c) = N(1 + c·m) at (N, m) = (64, 16), the only configuration in the grid that reaches ε: 115 / 166 / 320 / 576 / 1088 member-equivalents for c = 0.05 / 0.1 / 0.25 / 0.5 / 1. **Break-even c* ≈ 0.44**: probes are cheaper only if a probe costs less than about 44 % of a member. This value is uncertain: a landscape bootstrap of the whole decision (post hoc, after review, `code/phys/p1d_cstar_boot.py`) gives c* between 0.38 and 0.94 (95 %), and in 12 % of resamples one side never reaches ε, so c* is undefined. Read it as "somewhere between about 0.4 and 0.9, possibly undefined". By flip count alone (c ≈ 0.25, §9.1) probes would need 320 against 512; but fan-out and routing are not modelled, so this is not a hardware advantage (ChatGPT, round 2).

Stability (§10.3): the cheapest configuration differs between landscapes; on 6 of 24 landscapes nothing in either grid reaches ε. At c = 0.25 the most frequent cheapest choice is (64, 16) (5 landscapes); at c = 1 members only (N′ = 256 or 512, 10 landscapes).

## Descriptive
- By gap tercile (N = 64): with few probes the longest gaps are worst (m = 1: 0.20 / 0.21 / 0.30); with m ≥ 4 the shortest gaps are worst (m = 16: 0.100 / 0.075 / 0.073) — after a short gap the probes have barely spread from the latches.
- Secondary regime (3 per τ_w), N = 64: m = 16 gives 0.091. Speed mismatch at N = 64, m = 16: κ = 1/2 0.19, κ = 2 0.13.
- The evaluation landscapes were harder than the development ones (R6 at N = 64, m = 4: 0.07 on 7–12, 0.14 here; R3 bound 0.074 here vs 0.045 on P1c's 37–60).

## Reading
Caveat (separate Claude): the probes in this simulation are exact draws from the free-run propagator over the actual gap, i.e. ideal probe chains; a real probe chain would add its own errors. ChatGPT asked for simulated probe chains instead. An exact draw from exp(τκQ_β)(x̄, ·) has the same law as a chain simulated from x̄ for τ, so the two should agree up to Monte Carlo noise; checked post hoc on landscapes 61–66, N = 64 (`code/phys/p1d_simprobe_check.py`, `results/phys/p1d_simprobe_check.txt`): medians 0.216 vs 0.191 (m = 1), 0.091 vs 0.089 (m = 4), 0.067 vs 0.058 (m = 16), per-landscape differences of both signs. What is idealised is that probes follow the members' model generator exactly and start instantly from the latch; a physical probe would add its own device errors and set-up time (not modelled).

A readout a chip could produce, with ideal probes, exists: restart free-running probe chains from each member's stored state and count where they are. With 64 members and 16 probes each it comes within ε of the exact filter in the median, but not on every landscape. It needs about 1,100 chains, or 512 members without probes. Whether probes save anything depends on how cheap a probe chain is relative to a full member (break-even ≈ 0.44), which is a hardware question for P4. Limits: one world family, M = 32, a narrow pass, unmodelled fan-out, pulse speed-up (10–30×) and coupling reset from P1c.

## Reviews of this result
- Separate Claude: accept after fixes — no bug (c* = 7/16 computed correctly, only (64, 16) qualifies, bootstrap and stability as registered); report c*'s uncertainty (done: 0.38–0.94, undefined in 12 %); probes are ideal draws (done). Next: pause the probe line; a P4 cost estimate of c with fan-out and routing would settle it, P2 would not.
- ChatGPT: accept after fixes — replace oracle sampling by simulated probe chains before claiming a chip-readable readout (done as a check: same law, agreement within noise; device errors still unmodelled). c* is conditional on a linear chain-cost model.
- Gemini: accept the result as is — c* is an arithmetic break-even, not a hardware verdict; development landscapes were easier; next: a P4 cost-feasibility estimate charging latch, fan-out and pulse overhead against c*, and pause if realistic probe costs exceed it; not P2 yet.
