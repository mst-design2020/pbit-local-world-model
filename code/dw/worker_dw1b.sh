#!/bin/bash
# DW1 stage 1B queue (restartable: skips finished units). usage: bash worker_dw1b.sh OUTDIR [P]
OUT=${1:-/tmp/dw1b}; P=${2:-4}
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
cd "$(dirname "$0")"
jobs() {
  for rep in 1 2; do for inst in 1 2 3 4 5 6; do
    for J in 1.2 1.0; do for snr in mid hi lo; do for rho in 0 0.003 0.01 0.03 0.1 0.3; do
      echo "$J $snr $rho $inst $rep"; done; done; done
    if [ $rep -eq 1 ] && [ $inst -le 2 ]; then for rho in 0 0.003 0.01 0.03 0.1 0.3; do echo "0.0 mid $rho $inst $rep"; done; fi
  done; done
}
jobs | while read J snr rho inst rep; do
  f="$OUT/J${J}_${snr}_r${rho}_i${inst}_k${rep}.json"
  [ -s "$f" ] || echo "$J $snr $rho $inst $rep $f"
done | xargs -P "$P" -L 1 bash -c 'python3 dw1brun.py $0 $1 $2 $3 $4 $5.tmp all 1000 2>/dev/null && mv $5.tmp $5'
