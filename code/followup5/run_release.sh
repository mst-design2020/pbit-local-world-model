#!/bin/bash
# 12-10: stop-release test (release), maps 1-3, problems 1-4, 2 repeats, no-change and block courses, two warm-start networks.
OUT=${OUT:-/home/user/s16_release}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"; mkdir -p "$OUT"
for r in 1 2 3; do for q in 1 2 3 4; do echo "$r $q"; done; done | xargs -P 4 -n 2 sh -c \
 'python s16.py --rooms $0 --qfrom $1 --nq 1 --size 16 --kinds none,block --agents net_A1B1C1_D2,net_A1B0C0_D8 --out '"$OUT"' --set "{\"reps\":2,\"min_L_mult\":1.0,\"release\":true}" > '"$OUT"'/log_r$0_q$1.txt 2>&1'
echo DONE
