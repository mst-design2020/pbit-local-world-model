#!/bin/bash
# run several (room qfrom nq) chunks one after another: bash run_s17_chain.sh OUT REPS "r:qfrom:nq" ...
cd "$(dirname "$0")"; OUT=$1; REPS=$2; shift 2
for c in "$@"; do IFS=: read r q n <<< "$c"; ./run_s17.sh "$OUT" "$r" "$q" "$n" "$REPS"; done
