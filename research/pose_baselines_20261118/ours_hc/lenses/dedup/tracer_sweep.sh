#!/bin/bash
# tracer-side seed settings, one trace job at a time on GPU1, suppression off; then label + pair features
cd $CAMPAIGN/ours_hc/lenses/dedup
PY=$PY
run(){ name=$1; shift; CUDA_VISIBLE_DEVICES=1 taskset -c 0-7 $PY dump_raw.py val $name "$@" | tail -1; taskset -c 0-7 $PY diag.py val $name; taskset -c 0-7 $PY pairs.py val $name; echo done $name; }
run sep8 tip_seed_separation=8.0
run sep12 tip_seed_separation=12.0
run sep16 tip_seed_separation=16.0
run nms6 tip_nms_radius=6
run nms8 tip_nms_radius=8
run id0.5 identity_scale=0.5
run id2 identity_scale=2.0
