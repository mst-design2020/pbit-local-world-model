#!/bin/bash
# s17 worker: bash run_s17.sh OUT ROOMS QFROM NQ REPS   (one process; run several with different QFROM for parallel)
cd "$(dirname "$0")"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 s17stop.py --rooms "$2" --qfrom "$3" --nq "$4" --reps "$5" --out "$1"
