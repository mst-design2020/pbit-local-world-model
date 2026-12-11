#!/bin/bash
# size test 2 (12-11, plan_size2): bash run_size2.sh SIZE ROOMS   (problems 1-6, repeat 0, none/block, D=8n, B1C1; resumable)
cd "$(dirname "$0")"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 s17stop.py --size "$1" --rooms "$2" --qfrom 1 --nq 6 --reps 1 --kinds none,block \
  --agents cur_B1C1_D8,e01_q_B1C1_D8,e01fix_q_B1C1_D8,res_q_B1C1_D8,res_qb_B1C1_D8,vi_model,vi_true --out /mnt/project-files/akane-research/sims/e22/s17/size
