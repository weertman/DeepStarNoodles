#!/usr/bin/env bash
# Preliminary timing of the frozen predictor on pose-a (shared RTX A5000): batch 1, 8, 32 over all 478 val crops.
# GPU state is logged every 5 s during the run (final/prelim_timing_gpu.log) to show any sharing.
set -e
MK=/workspace/pb/methods/keypoint_rcnn; F=$MK/final; cd /workspace/pb
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 5 > $F/prelim_timing_gpu.log &
SMI=$!
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > $F/prelim_timing_gpu_apps_before.txt
$MK/venv/bin/python harness/run_predictor.py --predictor $F/predictor.py --config $F/config.json \
  --labels data/val.jsonl --bench --batch-sizes 1,8,32 --bench-out $F/prelim_timing.json
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > $F/prelim_timing_gpu_apps_after.txt
kill $SMI
echo BENCHDONE
