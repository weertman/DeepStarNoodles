#!/bin/bash
# Run DEKR inference on pose-c (raw.pkl only, quick default scoring), then the DEKR post-processing grid locally
# (pose-c has a 7.65-CPU quota shared with training). Run from the local base B.
# usage: dekr_raw_local.sh <shuffle> <snapshot name e.g. snapshot-008.pt> <exp dir under runs/> '<predictor json>' '<extra top-level json fields>'
SH=$1; SN=$2; EXP=$3; PRED=$4; EXTRA=${5:-}
[ -n "$EXTRA" ] && EXTRA=", $EXTRA"
B=$(pwd)
harness/pod pose-c "cd /workspace/pb/methods/dlc; S=\$(ls \$PWD/runs/projK8/dlc-models-pytorch/iteration-0/*shuffle$SH/train/$SN); d=runs/$EXP; mkdir -p \$d; echo '{\"proj\": \"/workspace/pb/methods/dlc/runs/projK8\", \"shuffle\": $SH, \"snapshot\": \"'\$S'\", \"predictor\": $PRED$EXTRA}' > \$d/cfg.json; OMP_NUM_THREADS=2 venv/bin/python code/evaluate.py --cfg \$d/cfg.json --out \$d > \$d/infer.log 2>&1; grep -c precision \$d/infer.log" >/dev/null
L=methods/dlc/local_eval/$EXP; mkdir -p $L
harness/pod pose-c --get /workspace/pb/methods/dlc/runs/$EXP/raw.pkl $L/raw.pkl
harness/pod pose-c --get /workspace/pb/methods/dlc/runs/$EXP/cfg.json $L/cfg.json
PB_ROOT=$B CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 taskset -c 16-27 ~/miniforge3/envs/pytorch-cu124/bin/python methods/dlc/code/evaluate.py --cfg $L/cfg.json --out $L --grid --grid-dekr --raw $L/raw.pkl --pool 12 > $L/eval.log 2>&1
echo "$EXP $(grep group_macro $L/eval.log | cut -c1-300)"
