#!/usr/bin/env bash
cd /workspace/pb; MK=/workspace/pb/methods/keypoint_rcnn; A=$MK/audit; mkdir -p $A
nvidia-smi --query-gpu=memory.used --format=csv,noheader > $A/gpu_before.txt
for C in config config_single; do
  $MK/venv/bin/python harness/run_predictor.py --predictor $MK/final/predictor.py --config $MK/final/$C.json \
    --labels data/val.jsonl --batch 4 --out $A/val_preds_$C.json > $A/run_$C.log 2>&1
  $MK/venv/bin/python harness/score.py --pred $A/val_preds_$C.json --split val --out $A/val_metrics_$C.json > /dev/null 2>>$A/run_$C.log
  echo "done $C"
done
echo ALLDONE
