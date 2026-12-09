#!/bin/bash
# s12 main run: rooms 1-6 x sizes 16/24/32 x 30 problems. Skips jobs whose output exists. Runs 4 at a time.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=../../results/followup4/s12_compare; G=../../logs/followup4/s12_compare
mkdir -p $O $G
jobs=()
for r in 1 2 3 4 5 6; do
  jobs+=("32 $r 1 15" "32 $r 16 30" "24 $r 1 30" "16 $r 1 30")
done
for j in "${jobs[@]}"; do echo "$j"; done | while read n r a b; do
  f=$O/n${n}_r${r}_q${a}-${b}.json
  [ -f "$f" ] || echo "$n $r $a $b"
done | xargs -P 4 -L 1 bash -c 'python3 s12.py --size $0 --rooms $1 --qfrom $2 --qto $3 --nq 30 --out '$O' > '$G'/n$0_r$1_q$2-$3.log 2>&1'
