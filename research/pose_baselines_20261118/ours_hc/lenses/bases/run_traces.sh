#!/bin/bash
cd $CAMPAIGN/ours_hc/lenses/bases
PY=$PY
run() { CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 taskset -c 0-7 $PY trace_save_raw.py val "$1" "$2" 2>&1 | tail -1; }
run bmp0.6 '{"BASE_MIN_PROB": 0.6}'
run bmp0.7 '{"BASE_MIN_PROB": 0.7}'
run bst0.4 '{"base_state_threshold": 0.4}'
run bhr3 '{"base_hit_radius": 3.0}'
run bthr0.1_bhr10 '{"base_threshold": 0.1, "base_hit_radius": 10.0}'
echo ALLDONE
