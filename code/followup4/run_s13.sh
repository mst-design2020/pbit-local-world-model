#!/bin/bash
# s13: same 540 problems and seeds as s12 main; single chain; adds the local-settle rule (own-value scale). Resumable per problem.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SET='{"M":1,"rhat":[],"patience":[],"local_eps":[3.0,1.0,0.3,0.1]}'
O=../../results/followup4/s13_local; G=../../logs/followup4/s13_local
mkdir -p $O $G
for r in 1 2 3 4 5 6; do for n in 32 24 16; do echo "$n $r"; done; done | while read n r; do
  [ -f $O/n${n}_r${r}_q1-30.json ] || echo "$n $r"
done | xargs -P 4 -L 1 bash -c 'python3 s12.py --size $0 --rooms $1 --nq 30 --out '$O' --set '"'$SET'"' > '$G'/n$0_r$1.log 2>&1'
