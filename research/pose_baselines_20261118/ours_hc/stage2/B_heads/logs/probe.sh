#!/bin/bash
cd $CAMPAIGN/ours_hc/stage2/B_heads
export CUDA_VISIBLE_DEVICES=0
PY=$PY
for s in cj blur3 blur6 down0.35 down0.2 noise0.1 jpeg10 zoom0.55 blur3+noise0.05+jpeg25 down0.3+noise0.05 zoom0.6+down0.5+blur2; do
  taskset -c 52-62 $PY collect.py --source "aug:$s" --limit 256 --out "data/probe/$s.pkl" > /dev/null 2>&1
  $PY analysis/stats.py "data/probe/$s.pkl"
done
