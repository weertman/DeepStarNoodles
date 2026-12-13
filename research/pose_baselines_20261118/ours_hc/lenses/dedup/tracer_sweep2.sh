#!/bin/bash
cd $CAMPAIGN/ours_hc/lenses/dedup
PY=$PY
run(){ name=$1; shift; CUDA_VISIBLE_DEVICES=1 taskset -c 0-7 $PY dump_raw.py val $name "$@" | tail -1; taskset -c 0-7 $PY diag.py val $name; taskset -c 0-7 $PY pairs.py val $name; taskset -c 0-7 $PY eval_dump.py $name; echo done $name; }
run id0.7 identity_scale=0.7
run id0.35 identity_scale=0.35
run id0.85 identity_scale=0.85
