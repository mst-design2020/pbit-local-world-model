#!/bin/bash
# DW1 stage 1 queue: skips units whose output already exists (restartable). usage: bash worker_dw1.sh OUTDIR [P]
OUT=${1:-/tmp/dw1_s1}; P=${2:-4}
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
cd "$(dirname "$0")"
jobs() {
  for inst in 1 2 3 4 5 6; do
    for J in 1.2 1.0; do for snr in mid hi lo; do for rho in 0 0.003 0.01 0.03 0.1 0.3; do
      echo "$J $snr $rho $inst"; done; done; done
    if [ $inst -le 4 ]; then for rho in 0 0.003 0.01 0.03 0.1 0.3; do echo "0.0 mid $rho $inst"; done; fi
  done
}
jobs | while read J snr rho inst; do
  f="$OUT/J${J}_${snr}_r${rho}_i${inst}.json"
  [ -s "$f" ] || echo "$J $snr $rho $inst $f"
done | xargs -P "$P" -L 1 bash -c 'python3 dw1run.py $0 $1 $2 $3 1 $4.tmp all 1000 && mv $4.tmp $4'
