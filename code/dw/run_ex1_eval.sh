#!/bin/bash
# EX1 (plan v7) evaluation set: seeds 1801-1992 (N = 192), rho 0.003 and 0.1. c and eps per rho come from
# results/dw/ex1/eval_cfg.json (fixed on the selection set before registration). Re-running skips finished files;
# every start and failure is appended to eval/attempts.log (plan: at most two re-runs per file).
cd "$(dirname "$0")"; O=../../results/dw/ex1/eval; CFG=../../results/dw/ex1/eval_cfg.json; mkdir -p $O
export DW_WIN=16 DW_SHADOW=1024
[ -s $CFG ] || { echo "missing $CFG"; exit 1; }
python3 -c "import json;c=json.load(open('$CFG'));[float(c[r][k]) for r in ('0.003','0.1') for k in ('DW_ISCALE','DW_EPS')]" || { echo "bad $CFG"; exit 1; }
get() { python3 -c "import json;print(json.load(open('$CFG'))['$1']['$2'])"; }
{ for i in $(seq 1801 1992); do for r in 0.003 0.1; do
    c=$(get $r DW_ISCALE); e=$(get $r DW_EPS)
    f=$O/main_r${r}_i${i}.json; [ -s $f ] || echo "1 0 $r $i $f WG16g,WGd16g,WG1024g,WGw1024g,WGl1024g,WGs1024g,WG16,WG1024"
    f=$O/gc_r${r}_i${i}.json;   [ -s $f ] || echo "$c 0 $r $i $f WGc1024g"
    f=$O/ge_r${r}_i${i}.json;   [ -s $f ] || echo "1 $e $r $i $f WGe1024g"
  done; done; } | xargs -r -P "${NPROC:-4}" -L 1 bash -c 'echo "$(date -u +%FT%TZ) start $4" >> $(dirname $4)/attempts.log; DW_ISCALE=$0 DW_EPS=$1 python3 dw2run.py 8 1.2 mid $2 $3 $4.tmp $5 1000 && mv $4.tmp $4 || echo "$(date -u +%FT%TZ) fail $4" >> $(dirname $4)/attempts.log'
echo DONE
