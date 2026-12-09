#!/bin/bash
# s14: same 540 problems (rooms 1-6) as s12; adds the remaining-drift rule with accuracy targets. Resumable per problem.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SET='{"M":1,"rhat":[],"patience":[],"local_eps":[0.3],"target2":[0.1,0.05,0.03]}'
O=../../results/followup4/s14_target; G=../../logs/followup4/s14_target
mkdir -p $O $G
for r in 1 2 3 4 5 6; do for n in 32 24 16; do echo "$n $r"; done; done | while read n r; do
  [ -f $O/n${n}_r${r}_q1-30.json ] || echo "$n $r"
done | xargs -P 4 -L 1 bash -c 'python3 s12.py --size $0 --rooms $1 --nq 30 --out '$O' --set '"'$SET'"' > '$G'/n$0_r$1.log 2>&1'
