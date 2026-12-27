#!/bin/sh
# usage: build.sh n F [LS] [S] -> build/obj_n_F_LS_S/Vpgibbs
set -e
D=$(cd "$(dirname "$0")" && pwd); LS=${3:-4}; S=${4:-1}; O=$D/build/obj_$1_$2_${LS}_$S; mkdir -p $O
python3 $D/gen_pgibbs.py $1 $2 $O/pgibbs.v $LS $S >/dev/null
verilator -Wno-fatal --cc --exe --build -O2 -Mdir $O --top-module pgibbs $O/pgibbs.v $D/tb_pgibbs.cpp -o Vpgibbs >/dev/null
echo $O/Vpgibbs
