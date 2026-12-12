#!/bin/bash
# One process, several students sharing the augmented batch stream and the H9 teacher forward (train_multi.py);
# stage-2 strong-aug recipe (= control A's command), 80 epochs, seed 20261120.
#   bash launch_multi.sh <tag> "<students spec>"
TAG=$1; SPEC=$2
D=$CAMPAIGN/ours_hc/fused/distill
PY=$PY
cd $D/code
export CUDA_VISIBLE_DEVICES=${GPU:-1} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nohup taskset -c ${CPUS:-24-35} $PY train_multi.py --trunk yolo --epochs 80 --batch 16 --lr 4e-4 --lr_bb 2e-4 --qtau 4 --match_spow 1 --score_final 1 \
  --val_every 10 --seed 20261120 --aug strong --threads 8 --out ../runs --students "$SPEC" > $D/runs/multi_$TAG.stdout 2>&1 &
echo $! > $D/runs/multi_$TAG.pid
