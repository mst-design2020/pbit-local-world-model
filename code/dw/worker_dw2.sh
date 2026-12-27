#!/bin/bash
# usage: worker_dw2.sh OUTDIR N J SNR METHODS TAG "INSTS" "RHOS" [PAR]
# restartable: skips units whose json exists
OUT=$1; N=$2; J=$3; SNR=$4; METHODS=$5; TAG=$6; INSTS=$7; RHOS=$8; PAR=${9:-2}
D=$(dirname "$0"); mkdir -p "$OUT"
for i in $INSTS; do for r in $RHOS; do f="$OUT/${TAG}_n${N}_J${J}_${SNR}_r${r}_i${i}.json"; [ -s "$f" ] || echo "$N $J $SNR $r $i $f"; done; done |
  xargs -P "$PAR" -L 1 bash -c 'python3 '"$D"'/dw2run.py $0 $1 $2 $3 $4 $5.tmp '"$METHODS"' && mv $5.tmp $5'
