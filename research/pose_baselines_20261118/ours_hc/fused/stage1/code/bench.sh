#!/bin/bash
# Interleaved harness benchmark on GPU0 (shared): fused stage-1 predictor vs the YOLO26s-pose base predictor, 2 reps each.
#   bash bench.sh <config.json> <tag>
set -e
B=$CAMPAIGN
S1=$B/ours_hc/fused/stage1
CFG=$1; TAG=$2
PY=$PY
PYY=$B/ours_hc/fusion/late/yolo_venv/bin/python
export CUDA_VISIBLE_DEVICES=0
for rep in 1 2; do
  taskset -c 48-63 $PY $B/harness/run_predictor.py --predictor $S1/code/predictor.py --config $CFG --labels $B/data/val.jsonl \
    --bench --batch-sizes 1,16,32 --bench-crops 160 --bench-out $S1/runs/bench_${TAG}_$rep.json
  (cd $B/methods/yolo_pose/final && taskset -c 48-63 $PYY $B/harness/run_predictor.py --predictor predictor.py --config config_base.json \
    --labels $B/data/val.jsonl --bench --batch-sizes 1,16,32 --bench-crops 160 --bench-out $S1/runs/bench_yolo_base_${TAG}_$rep.json)
done
