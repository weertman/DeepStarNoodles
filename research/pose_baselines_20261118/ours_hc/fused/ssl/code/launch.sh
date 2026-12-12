#!/bin/bash
# Hybrid SSL-trunk runs: the E11 recipe (score from the final curve, score-aware matching, qtau 4, ktip 16) with SSL settings:
# backbone lr 6e-5 = 0.15x head lr 4e-4, layer-wise decay 0.8 per stage, pretrained YOLO neck lr 2e-4, adapters 4e-4,
# 1000-step warm-up, drop path 0.1, 40 epochs. Usage: bash launch.sh <name> <extra args...>
N=$1; shift
cd $CAMPAIGN/ours_hc/fused/ssl/code
mkdir -p ../runs/$N
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup taskset -c 32-47 $PY train.py \
  --out ../runs/$N --epochs 40 --batch 16 --lr 4e-4 --lr_bb 6e-5 --llrd 0.8 --lr_neck 2e-4 --warm 1000 --drop_path 0.1 \
  --qtau 4 --match_spow 1 --score_final 1 --val_every 8 --threads 8 --seed 20261120 "$@" > ../runs/$N/stdout.log 2>&1 &
echo $! > ../runs/$N/pid
