#!/bin/bash
# Base version (single model e15, single pass): val predictions + score, then label-free test predictions. pose-a.
cd /workspace/pb
F=methods/keypoint_rcnn/final; PY=methods/keypoint_rcnn/venv/bin/python
nvidia-smi --query-gpu=memory.used --format=csv,noheader > $F/base_gpu_state_before.txt
$PY harness/run_predictor.py --predictor $F/predictor.py --config $F/config_base.json --labels data/val.jsonl --batch 4 --out $F/val_preds_base.json > $F/val_base.log 2>&1
$PY harness/score.py --pred $F/val_preds_base.json --split val --out $F/val_metrics_base.json >> $F/val_base.log 2>&1
$PY harness/run_predictor.py --predictor $F/predictor.py --config $F/config_base.json --labels test_public/crops.jsonl --batch 4 --out $F/test_preds_base.json > $F/test_base.log 2>&1
echo DONE >> $F/test_base.log
