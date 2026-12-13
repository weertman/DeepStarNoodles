#!/bin/bash
# private refreshed generation (cycle $1) of the 4,062 TRAIN crops into B_heads/study (published hydra.pt)
export DEEPSTARNOODLES_ROOT=$DSN_REPO CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
S2=$CAMPAIGN/ours_hc/stage2
taskset -c 12-21,25,27 $PY $S2/scripts/generate_refreshed_tracer_cache.py \
  --study-root $S2/B_heads/study --checkpoint $DSN_REPO/MODELS/hydra.pt \
  --normalization-json $S2/scripts/noodle_tracer_published_normalization.json \
  --cycle $1 --seed 20261011 --device cuda:0 --batch-size 8 --cpu-workers 10
