#!/usr/bin/env bash
# Round 8: end-to-end run of an existing config through harness/run_predictor.py + score.py.
#   bash code/e2e_cfg.sh <config name without .json>   (run from /workspace/pb/methods/keypoint_rcnn)
set -e
N=$1; MK=/workspace/pb/methods/keypoint_rcnn; mkdir -p $MK/runs/r8_e2e
cd /workspace/pb
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $MK/venv/bin/python harness/run_predictor.py --predictor $MK/code/predictor.py \
  --config $MK/configs/$N.json --labels data/val.jsonl --batch 4 --out $MK/runs/r8_e2e/preds_$N.json
$MK/venv/bin/python harness/score.py --pred $MK/runs/r8_e2e/preds_$N.json --split val --out $MK/runs/r8_e2e/metrics_$N.json > /dev/null
echo "e2e done $N"; grep -h '"f1"\|"precision"\|"recall"\|group_macro\|chamfer_median' $MK/runs/r8_e2e/metrics_$N.json | head -5 | tr -d '\n '; echo
