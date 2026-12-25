#!/bin/bash
# usage: worker_ts1.sh QUEUE OUTDIR REPS
# QUEUE lines: n snr J inst cond ; each unit runs reps 0..REPS-1 into OUTDIR/n{n}_{snr}_J{J}_i{inst}_{cond}.json
Q=$1; OUT=$2; REPS=$3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $OUT/claim
D=$(dirname $(readlink -f $0))
while read n snr J inst cond; do
  [ -z "$n" ] && continue
  f=$OUT/n${n}_${snr}_J${J}_i${inst}_${cond}.json
  [ -f $f ] && continue
  mkdir $OUT/claim/n${n}_${snr}_J${J}_i${inst}_${cond} 2>/dev/null || continue
  python3 $D/ts1run.py $n $snr $J $inst 0 $REPS $f $cond ${METHODS:-all} > $f.log 2>&1 || rmdir $OUT/claim/n${n}_${snr}_J${J}_i${inst}_${cond}
done < $Q
