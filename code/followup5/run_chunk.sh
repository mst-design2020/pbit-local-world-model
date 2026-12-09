#!/bin/bash
# usage: run_chunk.sh OUT ROOM QFROM NQ REPS SIZE  -- one process per kind of change, BLAS single-threaded
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"; mkdir -p "$1/logs"
for k in block gust drift none; do
  python s16.py --rooms "$2" --qfrom "$3" --nq "$4" --size "${6:-16}" --kinds $k --out "$1" --set "{\"reps\":$5,\"min_L_mult\":1.0}" >> "$1/logs/r$2_q$3_$k.txt" 2>&1 &
done
wait
