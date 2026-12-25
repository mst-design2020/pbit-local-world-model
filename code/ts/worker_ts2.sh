#!/bin/bash
# usage: worker_ts2.sh QUEUE OUTDIR REPS ; QUEUE lines: n snr J inst [tag methods] (tag '-' = none; methods default all)
Q=$1; OUT=$2; REPS=$3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $OUT/claim
D=$(dirname $(readlink -f $0))
while read n snr J inst tag meth; do
  TAG=""; [ -n "$tag" ] && [ "$tag" != "-" ] && TAG=$tag
  METHODS=${meth:-all}
  [ -z "$n" ] && continue
  f=$OUT/n${n}_${snr}_J${J}_i${inst}${TAG}.json
  [ -f $f ] && continue
  mkdir $OUT/claim/n${n}_${snr}_J${J}_i${inst}${TAG} 2>/dev/null || continue
  python3 $D/ts2run.py $n $snr $J $inst 0 $REPS $f ${METHODS:-all} > $f.log 2>&1 || rmdir $OUT/claim/n${n}_${snr}_J${J}_i${inst}${TAG}
done < $Q
