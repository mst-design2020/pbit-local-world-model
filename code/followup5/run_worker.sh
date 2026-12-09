#!/bin/bash
# Resumable worker for s16 stage 2. Units = (map, two problems, kind of change), 4 repeats, all agents.
# Start 4 workers in parallel; each claims the next free unit (mkdir is atomic), runs it, marks it done, and stops
# taking new units after LIMIT seconds (to fit one background task). If everything stopped (e.g. a restart),
# run "rm -rf $OUT/claim" first when no s16.py is running, then start workers again: finished episodes are skipped.
OUT=${OUT:-/mnt/project-files/akane-research/sims/e22/s16/results_s16}; LIMIT=${LIMIT:-4800}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"; mkdir -p "$OUT/done" "$OUT/claim" "$OUT/logs"; t0=$(date +%s)
for r in 1 2 3 4 5 6; do for q in 1 3 5 7 9 11; do for k in block gust drift none; do
  u="n16_r${r}_q${q}_$k"
  [ -e "$OUT/done/$u" ] || [ -e "$OUT/done/n16_r${r}_q${q}" ] && continue
  mkdir "$OUT/claim/$u" 2>/dev/null || continue
  python s16.py --rooms $r --qfrom $q --nq 2 --size 16 --kinds $k --out "$OUT" --set '{"reps":4,"min_L_mult":1.0}' >> "$OUT/logs/r${r}_q${q}_$k.txt" 2>&1 && touch "$OUT/done/$u"
  [ $(( $(date +%s) - t0 )) -gt $LIMIT ] && { echo "time limit"; exit 0; }
done; done; done
echo ALL_DONE
