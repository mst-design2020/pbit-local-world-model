#!/bin/bash
# Resumable queue for s16 stage 2 (planned scale, 16x16): maps 1-6 x problems 1-12 x 4 repeats x 4 kinds.
# Each call runs the next chunk (one map, two problems) whose marker is missing; finished episodes are skipped by s16.py.
OUT=${OUT:-/mnt/project-files/akane-research/sims/e22/s16/results_s16}; mkdir -p "$OUT/done"
for r in 1 2 3 4 5 6; do for q in 1 3 5 7 9 11; do
  m="$OUT/done/n16_r${r}_q${q}"; [ -e "$m" ] && continue
  "$(dirname "$0")/run_chunk.sh" "$OUT" $r $q 2 4 16 && touch "$m"; echo "chunk r$r q$q"; exit 0
done; done
echo ALL_DONE
