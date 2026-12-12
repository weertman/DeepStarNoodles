#!/usr/bin/env bash
# Independent audit (2026-11-19): reproduce base val numbers with the frozen predictor + config_base.json.
cd /workspace/pb; MK=/workspace/pb/methods/keypoint_rcnn; A=$MK/audit; mkdir -p $A
nvidia-smi --query-gpu=memory.used --format=csv,noheader > $A/gpu_before_base.txt
sha256sum $MK/final/weights_base/e15_last.pt $MK/final/config_base.json $MK/final/predictor.py $MK/final/common.py > $A/hashes_base.txt
$MK/venv/bin/python harness/run_predictor.py --predictor $MK/final/predictor.py --config $MK/final/config_base.json \
  --labels data/val.jsonl --batch 4 --out $A/val_preds_base_audit.json > $A/run_base_audit.log 2>&1
$MK/venv/bin/python harness/score.py --pred $A/val_preds_base_audit.json --split val --out $A/val_metrics_base_audit.json > /dev/null 2>>$A/run_base_audit.log
echo BASEDONE >> $A/run_base_audit.log
