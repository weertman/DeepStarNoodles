#!/bin/bash
# Full-length distill run: stage-2 recipe (YOLO26s trunk, score from the final curve, score-aware matching, qtau 4),
# 80 epochs, seed 20261120, plus the one change given as extra arguments.
#   bash launch.sh <name> <cpus> [extra train.py args...]
NAME=$1; CPUS=$2; shift 2
S2=$CAMPAIGN/ours_hc/fused/distill
PY=$PY
mkdir -p $S2/runs/$NAME
cd $S2/code
export CUDA_VISIBLE_DEVICES=${GPU:-1} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nohup taskset -c $CPUS $PY train.py --trunk yolo --epochs 80 --batch 16 --lr 4e-4 --lr_bb 2e-4 --qtau 4 --match_spow 1 --score_final 1 \
  --val_every 10 --seed 20261120 --out ../runs/$NAME "$@" > $S2/runs/$NAME/stdout.log 2>&1 &
echo $! > $S2/runs/$NAME/pid
