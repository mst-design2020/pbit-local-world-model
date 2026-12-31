# Separate Claude on P1b v1 — proceed after fixes
Quick A1 check (primary regime, landscapes 1–4, 600 obs, N<=64): at kappa=1 the N->inf ensemble (no weights) is near Bayes (Delta/G −0.006..0.04). Raw histogram of 64 members: 0.5–0.8 at lambda 1e-3, 0.34–0.56 at 1e-2 (empty cells). Mixture readout mean_i K(x_i,.): ~0.07–0.12 at N=4, 0.01–0.03 at N=64. Freeze the readout and how a chip produces it (time-averaged window or p-bit conditional probabilities).
A1 does not model stage B (needs previous state in memory); add A1' = free-run then finite relaxation under F − log p(y|.) from current state.
T1 not well posed while readout open; report N->inf bias separately from finite-N variance; lambda chosen on development.
kappa meaningful: mismatch adds bias N can't remove; N->inf bias 0.005–0.14 at kappa 1/2, 0.04–0.09 at 2 -> band about factor 2. Add barrier/beta mismatch (devices change generator shape).
Prior work: feedback particle filter (Yang, Mehta & Meyn 2013), nudging/implicit PF (van Leeuwen), Savin & Deneve 2014 NeurIPS.
