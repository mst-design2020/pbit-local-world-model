# RESULT P4a — time and energy of the P1d configuration (2026-12-31 JST)

Plan: PLAN_P4a_v4_4.md (frozen f9be5c8eb). Ranges: results/phys/p4a_ranges.json (frozen f35d068, v6.6).
Code: code/phys/p4a_count.py, p4a_a2.py, p4a_energy.py. Results: results/phys/p4a_counts.json, p4a_a2.json, p4a_energy.json.
Each script was run once on the frozen inputs.

## Counts (landscapes 61-84, primary regime, per observation, mean over landscapes)
- The repeated P1d run reproduces the stored R6m16 loss exactly on all 24 landscapes (bit-identical).
- Uniformization attempts: members' free run 735, members' pulses 2,556, forward samples 11,759 (total 15,050).
  Forward samples are 78% of attempts.
- Pulse rates: the largest exit rate of the members' pulse generators is about the same as the free generator's
  (median ratio 1.0, range 0.86-1.77), not e^15 larger; the clipped pair energies do not produce large rates here.
- Attempts per chain: 11.5 over one gap (free), 36 for the slowest member's pulse.

## Conventional comparators
- Exact filter (eigenbasis): about 2.2k arithmetic operations + 288 exponentials per observation.
- Bootstrap particle filter A2b with a histogram readout (lambda chosen on landscapes 7-12): median Delta/G
  1.60 / 0.84 / 0.41 / 0.19 / 0.088 / 0.046 / 0.024 / 0.011 for N = 8 ... 1024; smallest qualifying N = 128
  (62.5% of landscapes at <= 0.1). For comparison, P1d needed 64 members + 1,024 forward samples for 0.095.
- In 92% of draws the cheapest qualifying conventional filter is the exact filter on the projected digital ASIC;
  in 7% the exact filter on a CPU.

## Primary outcome (thermal sMTJ, 10,000 draws)
- Energy per observation: sMTJ p-bit 7.5 uJ [1.8, 31] (median [5%, 95%]); cheapest conventional 87 nJ [12, 635].
- R_E = 89 [7.2, 1,083]. Per-landscape medians 38-165.
- The sMTJ energy is almost all static power x time (7.40 of 7.50 uJ): 1,088 chains x 63 devices biased for
  ~1 us per attempt. Reads, bias writes, fan-out, counters and shared digital work together are < 2 nJ.
- Break-even: R_E = 1 would need the static chain power to fall to about 0.2% of the drawn value (median).

## Feasibility gate (plan section 8)
- Pulse chip time (slowest member) / gap chip time: median 5.4 over landscapes (range 4.5-6.2); bound 0.1;
  99.8% of observations fail. The instant pulse of P1c/P1d needs 3 tau_obs of chain time, while a gap is about
  one tau_obs, so at the same device rate the pulse takes about 5x the gap, not 1/10 of it. The ratio does not
  depend on the device (it is a property of the algorithm). Critical-path chip time per observation: 50 us [18, 140].

## Reading (fixed in advance)
R_E median 89 > 10 and the gate fails: in this world there is no hardware case for the P1 configuration.
The next step is to change the world (a state space where exact and particle filtering are costly), not P2.

## Secondary results (reported in full; for this plan's verdict they can only make it less favourable to p-bits)
| case | R_E median [5%, 95%] |
|---|---|
| no power gating | 276 [22, 3,404] |
| pessimistic single-flip moves | 169 [13, 2,070] |
| XOR4 whitening | 353 [28, 4,329] |
| 2017 device (604 us) | 56,401 |
| ASIC overhead architecture-specific | 705 [62, 7,062] |
| bias current 0.1-1 uA (sensitivity) | 35 [2.7, 519] |
| 1 ns attempt time (speculative) | 0.16 [0.02, 1.3] |
| actuated sMTJ (9.6 ns cycle, 1.6 pJ) | 1.8 [0.45, 7.1] |
| FPGA p-bits (59-71 pJ per update) | 22 [3.1, 160] |

What drives the result: device speed. Because the bias path draws power continuously, energy scales with the
attempt time. At the ~us fluctuation times of demonstrated circuits the p-bit side is ~100x the exact filter;
at a speculative 1 ns it would be ~6x cheaper; faster actuated devices are near parity. None of these changes the
gate failure, which comes from the algorithm.

## Notes and limits
- No hardware was measured; all energies are literature ranges times counts. The pair unit is assumed to exist
  (optimistic). Forward samples are ideal draws in P1d (accuracy), here costed as simulated chains.
- The conventional ASIC is charged 1 operation per cycle at 100 MHz (assumed; this lengthens its time and so its
  static energy, which favours the p-bit side).
- The 32-cell world is small; the exact filter is cheap here, as expected in the plan.
