#!/bin/bash
# usage: run_s18.sh SIZE OUTDIR MAP [MAP ...]   (one map after another; finished episodes are skipped, so it can be re-run)
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SIZE=$1; OUT=$2; shift 2
for M in "$@"; do python3 s18.py --size "$SIZE" --maps "$M" --out "$OUT" 2>&1 | grep -v Warn; done
