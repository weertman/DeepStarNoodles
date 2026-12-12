#!/bin/bash
# Frozen-output tracer cache (published hydra.pt) of all 4,062 train crops + the 478 val crops (no test).
export DEEPSTARNOODLES_ROOT=$DSN_REPO CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4
S2=$CAMPAIGN/ours_hc/stage2
cd $S2
/usr/bin/time -v taskset -c 36-47 $PY scripts/cache_frozen_outputs.py \
  --stage all --cohort all --cache-splits train,validation \
  --split-dir $S2/splits --checkpoint $DSN_REPO/MODELS/hydra.pt \
  --output $S2/train_cache --device cuda:0 --batch-size 8 --num-workers 6
