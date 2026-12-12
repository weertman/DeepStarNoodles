#!/bin/bash
# Short Hydra fine-tune from MODELS/hydra.pt on the frozen train split (val only for the trainer's report).
# usage: CPUS=12-23 ./hydra_ft.sh NAME EPOCHS "extra trainer args"
set -e
D=$CAMPAIGN/ours_hc/stage2/D_hydra
S2=$D/..; ROOT=$DSN_REPO
NAME=$1; EP=$2; EXTRA=$3; CPUS=${CPUS:-12-23}
mkdir -p $D/hydra_runs/$NAME
cd $D
export PYTHONPATH=$CAMPAIGN/core_snapshot DEEPSTARNOODLES_ROOT=$ROOT
export CUDA_VISIBLE_DEVICES=${GPU:-0} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec taskset -c $CPUS $PY -m deepstarnoodles.train \
  --out-dir $D/hydra_runs/$NAME --train-index $S2/splits/train_index.csv --val-index $S2/splits/validation_index.csv \
  --ignore-shapes-dir $ROOT/DATA/noodles_final_20261026/ignore_masks --init-checkpoint $ROOT/MODELS/hydra.pt \
  --seed ${SEED:-20261120} --batch-size 8 --epochs $EP --degrade-p 0.4 --freeze-backbone \
  --embedding-dim 8 --embedding-loss-weight 0.5 --embedding-warmup-epochs 0 \
  --image-cache-dir $D/hydra_cache/images512 --num-workers 8 --save-every 1 --save-visuals-every 1000 \
  --lr ${LR:-3e-5} --lr-warmup-steps 100 --lr-final-factor 0.3 --ema-decay ${EMA:-0.995} $EXTRA
