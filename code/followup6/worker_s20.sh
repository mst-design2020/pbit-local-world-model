#!/bin/bash
# usage: worker_s20.sh QUEUE_DIR  -- takes units "SIZE OUT MAP KIND AGENTS SETJSON" from QUEUE_DIR/units.txt (claimed with mkdir),
# stops taking new units after 95 minutes; a unit cut short is re-run later (finished episodes are skipped).
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
Q=$1; T0=$(date +%s); i=0
while IFS= read -r line; do
  i=$((i+1)); [ -z "$line" ] && continue
  if [ $(( $(date +%s) - T0 )) -gt 5700 ]; then exit 0; fi
  mkdir "$Q/claim_$i" 2>/dev/null || continue
  set -- $line
  python3 s19.py --size $1 --maps $3 --out $2 --kinds $4 --agents "$5" --set "$6" 2>&1 | grep --line-buffered -v Warn
  touch "$Q/done_$i"
done < "$Q/units.txt"
