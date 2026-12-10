#!/bin/bash
# 12-10 review fix: start-of-episode reaching probability (psucc0) for the stage-1/2 problems, without rerunning whole episodes.
# Runs each episode for one step only (stop_after=1). At step 0 no change has happened yet and the A-on network state is the
# shared warm-up, so psucc0 does not depend on the kind of change; only the no-change course is run.
OUT=${OUT:-/home/user/s16_step0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"; mkdir -p "$OUT"
for r in 1 2 3; do for q in $(seq 1 12); do echo "$r $q"; done; done | xargs -P 4 -n 2 sh -c \
 'python s16.py --rooms $0 --qfrom $1 --nq 1 --size 16 --kinds none --out '"$OUT"' --set "{\"reps\":4,\"min_L_mult\":1.0,\"stop_after\":1}" > '"$OUT"'/log_r$0_q$1.txt 2>&1'
echo DONE
