#!/bin/bash
# Interleaved harness speed bench on GPU1 (shared): E22 (stage-1 single best, same 14.3 M network) vs the given distilled
# student config, 2 reps each, batch 1 / 16 / 32, 160 crops.
#   bash bench.sh <config.json> <tag>
set -e
B=$CAMPAIGN
D=$B/ours_hc/fused/distill
CFG=$1; TAG=$2
PY=$PY
export CUDA_VISIBLE_DEVICES=${GPU:-1}
for rep in 1 2; do
  taskset -c ${CPUS:-24-35} $PY $B/harness/run_predictor.py --predictor $B/ours_hc/fused/stage1/best/predictor.py \
    --config $B/ours_hc/fused/stage1/best/config_r3_e22.json --labels $B/data/val.jsonl --bench --batch-sizes 1,16,32 --bench-crops 160 \
    --bench-out $D/runs/bench_e22_${TAG}_$rep.json
  taskset -c ${CPUS:-24-35} $PY $B/harness/run_predictor.py --predictor $D/code/predictor.py --config $CFG --labels $B/data/val.jsonl \
    --bench --batch-sizes 1,16,32 --bench-crops 160 --bench-out $D/runs/bench_${TAG}_$rep.json
done
