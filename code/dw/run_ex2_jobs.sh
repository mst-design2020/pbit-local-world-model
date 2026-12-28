#!/bin/bash
# Run lines SHARD, SHARD+NSHARD, ... of a job list from gen_ex2_jobs.py with NPROC parallel processes.
# Finished outputs are skipped, so re-running continues. Usage: run_ex2_jobs.sh JOBFILE [SHARD] [NSHARD]
cd "$(dirname "$0")"; J=$1; SH=${2:-0}; NS=${3:-1}
awk -v s=$SH -v n=$NS '(NR-1)%n==s' "$J" | while read out r i meth env; do [ -s "$out" ] || echo "$out $r $i $meth $env"; done |
  xargs -r -P "${NPROC:-4}" -L 1 bash -c 'mkdir -p $(dirname $0); echo "$(date -u +%FT%TZ) start $0" >> $(dirname $0)/attempts.log; env $(echo $4 | tr , " ") python3 dw2run_fast.py 8 1.2 mid $1 $2 $0.tmp $3 1000 && mv $0.tmp $0 || echo "$(date -u +%FT%TZ) fail $0" >> $(dirname $0)/attempts.log'
echo DONE
