#!/bin/bash
cd $CAMPAIGN/ours_hc/stage2/B_heads
export CUDA_VISIBLE_DEVICES=0
PY=$PY
for s in val train1000 g0031; do taskset -c 52-62 $PY collect.py --source $s --out data/$s.pkl; done
