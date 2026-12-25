# Manifest: congestion-game report (report/crowd/report.md)

Where each reported number comes from. Scripts are in `code/crowd/`; set `TN_DIR` to a folder with the TransportationNetworks `*_net.tntp` / `*_trips.tntp` files for c2/c2b, and `OUT_DIR` for outputs. Random seeds are given in the scripts and in the file names (instance seed, β·t̄, D, data seed).

| Report section | Numbers | Script | Raw results | Summary note |
|---|---|---|---|---|
| 4, c1 (J1–J4, mean-field, sensor regret) | covariance errors, ESS per evaluation, BK/G1 ratios, PS errors | `c1.py`, `analyze_c1.py` | `c1/results/` (23 files) | `c1/results/summary.txt`, `c1/結果_c1_c1b_1225.md` |
| 4, c1b (PC correctness, 8×8 ESS ratio) | 0.007–0.059, 2.5–4.9, 4.4–5.2 travelers/step | `c1b.py` | `c1/results_c1b/` (S_* small, L_* 8×8) | `c1/結果_c1_c1b_1225.md` |
| 4, Metropolis-corrected pilot | ≈3.5× | `c1c.py` | (pilot, development instance only) | `c1/結果_c1_c1b_1225.md` |
| 4, c2 (travelers per step, 1/f; Sioux Falls ESS ratio) | 5.5–158.5; 1/f; 1.5–2.8 | `c2.py`, `c2_check.py` | `c2/results/` | `c2/結果_c2_1225.md` |
| 4, c2b (Chicago ESS ratio, M0, noise check) | 18.8–23.8; 0.106–0.123; 0.136; Sioux Falls 3.4 | `c2b.py`, `c2b_noise.py` | `c2/results_c2b/` (first run with lower cap: `c2/results_c2b_run1/`) | `c2/結果_c2_1225.md` |
| 5, runs 1–2 | Q1–Q4, Fisher ranks | `c3v2_run1.py` (run 1), `c3v2.py` (run 2), `analyze3.py` | `c3/results_run1/`, `c3/results_run2/` | `c3/集計_run1.txt`, `c3/集計_run2.txt`, `c3/結果_c3_1225.md` |
| 5, run 3 | Q1–Q4, KL ratios, s = 0.2, tc mode | `c3v3.py`, `analyze4.py` | `c3/results_run3/` (exact), `c3/results_run3pc/` (PC) | `c3/集計_run3.txt`, `c3/結果_c3_1225.md` |
| 5, run 3 post hoc (covariance/mean A2 vs A1, non-converged run) | 24/24, 9/24, 15/24 within 0.003; B 305/4/300/11 at 200 iterations | computed from `c3/results_run3/c_1.0_*.json` (fields `cf_cov_err`, `cf_mean_err`, `iters`, `dec`) | same | `c3/結果_c3_1225.md` (appendix) |
| 6, screening experiment | 4/40, 1/40, 0/40, regrets | `c4screen.py` | `c4/c4screen.json` | `c4/結果_c4_screen_1225.md` |

Plans written before each run (Japanese): `plans/crowd/PLAN_C1.md` (c1, c1b), `PLAN_C2.md` (c2, c2b and addendum), `PLAN_C3_v1.md`, `PLAN_C3.md` (v2 and the dated v3 amendment), `PLAN_C4_screen.md`. Prior-work notes: `plans/crowd/先行研究_*.md`.
