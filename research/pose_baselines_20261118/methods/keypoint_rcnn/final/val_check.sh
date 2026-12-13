#!/usr/bin/env bash
# Freeze check: final predictor end to end on val (batch 4 and batch 8) through harness/run_predictor.py, then
# harness/score.py. Scored with the method venv's python: the pod's system python3 lacks scipy, which score.py
# imports through core_snapshot.
set -e
MK=/workspace/pb/methods/keypoint_rcnn; F=$MK/final; cd /workspace/pb
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader > $F/val_gpu_state_before.txt
for B in 4 8; do
  [ -s $F/val_preds_b$B.json ] || $MK/venv/bin/python harness/run_predictor.py --predictor $F/predictor.py \
    --config $F/config.json --labels data/val.jsonl --batch $B --out $F/val_preds_b$B.json
  $MK/venv/bin/python harness/score.py --pred $F/val_preds_b$B.json --split val --out $F/val_metrics_b$B.json > /dev/null
  echo "done b$B"
done
echo ALLDONE
