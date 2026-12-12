#!/bin/bash
# One refreshed generation (pixel-space augmentation, Hydra rerun) of all 4,062 train crops, cycle N (default 31:
# draws not used by the published 30-cycle run, same released augmentation seed 20261011).
export DEEPSTARNOODLES_ROOT=$DSN_REPO CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1} OMP_NUM_THREADS=2
S2=$CAMPAIGN/ours_hc/stage2
/usr/bin/time -v taskset -c ${CPUS:-8-19} $PY $S2/scripts/generate_refreshed_tracer_cache.py \
  --study-root $S2/refresh_study --checkpoint $DSN_REPO/MODELS/hydra.pt \
  --normalization-json $S2/scripts/noodle_tracer_published_normalization.json \
  --cycle ${1:-31} --seed 20261011 --device cuda:0 --batch-size 8 --cpu-workers 12
