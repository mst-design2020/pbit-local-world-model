# Request for critical review: P1d result (2026-12-31)

Author: Masaya Kato (independent researcher). Prepared with Claude. You reviewed P1d v1.2. It was run once on fresh landscapes with all smoothing frozen on development landscapes. Please answer in English, under 200 words: (1) is the reading justified, or is there a bug or unfair setting (code: code/phys/p1c.py extra readouts, p1d_eval.py, p1d_analyze.py)? (2) is "gate passes narrowly; probes pay only below c* ≈ 0.44" an honest summary? (3) what is the single most useful next step for this line (for example moving to P2, the self-tuning of speed, temperature and window, or a P4 cost estimate), or should it pause here? One verdict: "accept the result as is", "accept after these fixes: ..." or "do not accept because ...".

---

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

Cheapest budget reaching ε: members only B_mem = 512 chains. Probes: B_probe(c) = N(1 + c·m) at (N, m) = (64, 16), the only configuration in the grid that reaches ε: 115 / 166 / 320 / 576 / 1088 member-equivalents for c = 0.05 / 0.1 / 0.25 / 0.5 / 1. **Break-even c* ≈ 0.44**: probes are cheaper only if a probe costs less than about 44 % of a member. By flip count alone (c ≈ 0.25, §9.1) probes would need 320 against 512; but fan-out and routing are not modelled, so this is not a hardware advantage (ChatGPT, round 2).

Stability (§10.3): the cheapest configuration differs between landscapes; on 6 of 24 landscapes nothing in either grid reaches ε. At c = 0.25 the most frequent cheapest choice is (64, 16) (5 landscapes); at c = 1 members only (N′ = 256 or 512, 10 landscapes).

## Descriptive
- By gap tercile (N = 64): with few probes the longest gaps are worst (m = 1: 0.20 / 0.21 / 0.30); with m ≥ 4 the shortest gaps are worst (m = 16: 0.100 / 0.075 / 0.073) — after a short gap the probes have barely spread from the latches.
- Secondary regime (3 per τ_w), N = 64: m = 16 gives 0.091. Speed mismatch at N = 64, m = 16: κ = 1/2 0.19, κ = 2 0.13.
- The evaluation landscapes were harder than the development ones (R6 at N = 64, m = 4: 0.07 on 7–12, 0.14 here; R3 bound 0.074 here vs 0.045 on P1c's 37–60).

## Reading
A readout a chip can produce exists: restart free-running probe chains from each member's stored state and count where they are. With 64 members and 16 probes each it comes within ε of the exact filter in the median, but not on every landscape. It needs about 1,100 chains, or 512 members without probes. Whether probes save anything depends on how cheap a probe chain is relative to a full member (break-even ≈ 0.44), which is a hardware question for P4. Limits: one world family, M = 32, a narrow pass, unmodelled fan-out, pulse speed-up (10–30×) and coupling reset from P1c.
