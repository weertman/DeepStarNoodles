#!/bin/bash
# Hydra fine-tune from MODELS/hydra.pt on the frozen train split (copy of stage2/D_hydra/hydra_ft.sh with the tiphead
# trainer copy, code/pkg). Backbone frozen; FPN + all heads trained. val only for the trainer's report.
# usage: code/hydra_ft.sh NAME EPOCHS "extra trainer args"
T=$CAMPAIGN/ours_hc/tiphead
S2=$CAMPAIGN/ours_hc/stage2; ROOT=$DSN_REPO
NAME=$1; EP=$2; EXTRA=$3
mkdir -p $T/hydra_runs/$NAME; cd $T/code
export PYTHONPATH=$T/code/pkg DEEPSTARNOODLES_ROOT=$ROOT CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nohup taskset -c 36-47 $PY -m deepstarnoodles.train \
  --out-dir $T/hydra_runs/$NAME --train-index $S2/splits/train_index.csv --val-index $S2/splits/validation_index.csv \
  --ignore-shapes-dir $ROOT/DATA/noodles_final_20261026/ignore_masks --init-checkpoint $ROOT/MODELS/hydra.pt \
  --seed ${SEED:-20261125} --batch-size 8 --epochs $EP --degrade-p 0.4 --freeze-backbone \
  --embedding-dim 8 --embedding-loss-weight 0.5 --embedding-warmup-epochs 0 \
  --image-cache-dir $T/hydra_cache/images512 --num-workers ${NW:-5} --save-every 1 --save-visuals-every 1000 \
  --lr ${LR:-3e-5} --lr-warmup-steps 100 --lr-final-factor 0.3 --ema-decay ${EMA:-0.995} $EXTRA > $T/logs/ft_$NAME.log 2>&1 &
