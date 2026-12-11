#!/bin/bash
# curve test (12-11, plan_curve.md): bash run_curve.sh SIZE ROOMS AGENTS   (problems 1-6, repeat 0, kind none, D=8n, B1C1; resumable)
cd "$(dirname "$0")"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 s17stop.py --size "$1" --rooms "$2" --qfrom 1 --nq 6 --reps 1 --kinds none \
  --agents "$3" --out /mnt/project-files/akane-research/sims/e22/s17/size
