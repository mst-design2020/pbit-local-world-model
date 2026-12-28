#!/bin/bash
# EX2 (plan v9) stage 0, descriptive: fixed decision block length b in {1,...,1024} (powers of two),
# rho in {0.001,...,0.3}, seeds 2001-2048. b<1024 uses the WGw arm with DW_WIN=b; b=1024 uses WG1024g.
# Uses dw2run_fast.py (same results as dw2run.py for regret and prediction scores; checked on 4 runs).
# Re-running skips finished files; starts and failures go to stage0/attempts.log.
cd "$(dirname "$0")"; O=../../results/dw/ex2/stage0; mkdir -p $O
export DW_SHADOW=1024
SEEDS=${SEEDS:-$(seq 2001 2048)}
{ for i in $SEEDS; do for r in 0.001 0.003 0.01 0.03 0.1 0.3; do for b in 1 2 4 8 16 32 64 128 256 512 1024; do
    f=$O/b${b}_r${r}_i${i}.json; [ -s $f ] && continue
    if [ $b = 1024 ]; then echo "16 $r $i $f WG1024g"; else echo "$b $r $i $f WGw1024g"; fi
  done; done; done; } | xargs -r -P "${NPROC:-4}" -L 1 bash -c 'echo "$(date -u +%FT%TZ) start $3" >> $(dirname $3)/attempts.log; DW_WIN=$0 python3 ${DWRUN:-dw2run_fast.py} 8 1.2 mid $1 $2 $3.tmp $4 1000 && mv $3.tmp $3 || echo "$(date -u +%FT%TZ) fail $3" >> $(dirname $3)/attempts.log'
echo DONE
