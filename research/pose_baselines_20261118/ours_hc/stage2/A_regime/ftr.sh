#!/bin/bash
# Multi-cycle fine-tune of the published tracer with the PUBLISHED refreshed recipe: every cycle regenerates the
# training cache (pixel-space flips/quarter turns/colour jitter of all 4,062 train crops, hydra.pt rerun), then trains
# STEPS updates resuming from the previous cycle (cycle 1 starts from MODELS/tracer.pt). Validation every cycle on the
# fixed 478-crop val cache. Generations are deleted after use (~28 GB each) unless --keep-generations is added.
# usage: finetune_refreshed.sh NAME CYCLES STEPS [AUG_SEED] [extra trainer args, quoted]
#   e.g. finetune_refreshed.sh rf_lr3e-5 4 4000 20261120 "--lr 1e-5 --min-lr 1e-5"
# -> runs/NAME/training/gNNNN/last.pt (+ metrics.csv); the final checkpoint is in runs/NAME/final.json.
# Env: CUDA_VISIBLE_DEVICES (default 1), CPUS (default 36-47).
set -euo pipefail
S2=$CAMPAIGN/ours_hc/stage2
NAME=$1; CYCLES=$2; STEPS=$3; AUGSEED=${4:-20261120}; EXTRA=${5:-}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1} OMP_NUM_THREADS=4 DEEPSTARNOODLES_ROOT=$DSN_REPO
export NOODLE_CACHE_CPU_WORKERS=12      # parallel generation: ~6.5 min instead of ~40 min
# reuse the fixed val cache (cache_fixed_split of hydra.pt, 478 crops) instead of re-caching it (~5 min) per run
if [ ! -f $S2/A_regime/runs/$NAME/validation/all/cache/validation_manifest.json ]; then
  mkdir -p $S2/A_regime/runs/$NAME/validation && cp -al $S2/val_fixed_template $S2/A_regime/runs/$NAME/validation/all; fi
/usr/bin/time -v taskset -c ${CPUS:-36-47} $PY $S2/A_regime/scripts/refreshed_regime.py \
  --output $S2/A_regime/runs/$NAME --checkpoint $DSN_REPO/MODELS/hydra.pt \
  --normalization-json $S2/scripts/noodle_tracer_published_normalization.json \
  --split-dir $S2/splits --cohort all --validation-cohort all \
  --init-checkpoint $DSN_REPO/MODELS/tracer.pt \
  --cycles $CYCLES --steps-per-cycle $STEPS --seed 20261120 --augmentation-seed $AUGSEED \
  --generation-batch-size 8 --device cuda:0 \
  --trainer-args "--hidden-size 128 --lr 3e-5 --min-lr 3e-5 --warmup-epochs 0 --rollout-from-start $EXTRA"
