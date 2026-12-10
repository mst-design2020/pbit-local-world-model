#!/bin/bash
# Resumable worker for s16 stage 2. Units = (map, one problem, kind of change), 4 repeats, all agents.
# Start 4 workers in parallel; each claims the next free unit (mkdir is atomic), runs it, marks it done, and stops
# taking new units after LIMIT seconds (to fit one background task). If everything stopped (e.g. a restart),
# run "rm -rf $OUT/claim" first when no s16.py is running, then start workers again: finished episodes are skipped.
OUT=${OUT:-/mnt/project-files/akane-research/sims/e22/s16/results_s16}; LIMIT=${LIMIT:-3000}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"; mkdir -p "$OUT/done" "$OUT/claim" "$OUT/logs"; t0=$(date +%s)
for r in 1 2 3 4 5 6; do for q in 1 2 3 4 5 6 7 8 9 10 11 12; do for k in block gust drift none; do
  u="one_n16_r${r}_q${q}_$k"
  [ -e "$OUT/done/$u" ] || { p=$(( q - (q+1)%2 )); [ -e "$OUT/done/n16_r${r}_q${p}_$k" ] || [ -e "$OUT/done/n16_r${r}_q${p}" ] || [ -e "$OUT/claim/n16_r${r}_q${p}_$k" ]; } && continue
  mkdir "$OUT/claim/$u" 2>/dev/null || continue
  python s16.py --rooms $r --qfrom $q --nq 1 --size 16 --kinds $k --out "$OUT" --set '{"reps":4,"min_L_mult":1.0,"clock_mult":[1,2,4,8]}' >> "$OUT/logs/r${r}_q${q}_$k.txt" 2>&1 && touch "$OUT/done/$u"
  [ $(( $(date +%s) - t0 )) -gt $LIMIT ] && { echo "time limit"; exit 0; }
done; done; done
echo ALL_DONE
