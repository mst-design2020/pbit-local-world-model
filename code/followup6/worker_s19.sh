#!/bin/bash
# usage: worker_s19.sh QUEUE_DIR  -- takes units "SIZE OUT MAP KIND [AGENT_PREFIXES]" from QUEUE_DIR/units.txt (claimed with mkdir),
# stops taking new units after 95 minutes so each call fits in a 2-hour slot; a timed-out unit is re-run (done episodes skipped).
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
Q=$1; T0=$(date +%s); i=0
while IFS= read -r line; do
  i=$((i+1)); [ -z "$line" ] && continue
  if [ $(( $(date +%s) - T0 )) -gt 5700 ]; then exit 0; fi
  mkdir "$Q/claim_$i" 2>/dev/null || continue
  set -- $line; SIZE=$1; OUT=$2; MAP=$3; KIND=$4; AGS=${5:-}
  if [ -n "$AGS" ]; then python3 s19.py --size $SIZE --maps $MAP --out $OUT --kinds $KIND --agents "$AGS" 2>&1 | grep --line-buffered -v Warn
  else python3 s19.py --size $SIZE --maps $MAP --out $OUT --kinds $KIND 2>&1 | grep --line-buffered -v Warn; fi
  touch "$Q/done_$i"
done < "$Q/units.txt"
