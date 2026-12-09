#!/bin/bash
# s15: held-out check on rooms 7-9 (never used before). Fixed in advance: PLAN_部屋7-9_答え合わせ.md. Resumable per problem.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SET='{"M":1,"rhat":[],"patience":[],"local_eps":[0.3],"target2":[0.1,0.05],"eps":[0.3]}'
mkdir -p s15 logs15
for r in 7 8 9; do for n in 32 24 16; do echo "$n $r"; done; done | while read n r; do
  [ -f s15/n${n}_r${r}_q1-30.json ] || echo "$n $r"
done | xargs -P 4 -L 1 bash -c 'python3 s12.py --size $0 --rooms $1 --nq 30 --out s15 --set '"'$SET'"' > logs15/n$0_r$1.log 2>&1'
