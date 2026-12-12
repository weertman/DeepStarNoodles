#!/bin/bash
# Fine-tune the published tracer on the fixed stage-2 train cache (published hydra.pt outputs, 4,062 train crops),
# with the trainer's output augmentation (flips, quarter turns, 0.02 logit noise), unchanged loss.
# usage: finetune.sh NAME EPOCHS STEPS_PER_EPOCH [extra trainer args...]
#   e.g. finetune.sh ft_check 2 2000            -> runs/ft_check/{last.pt,best.pt,metrics.csv,progress.json,gpu_mem.log}
# Env: CUDA_VISIBLE_DEVICES (default 1), CPUS (taskset list, default 36-47), STUDY (train study root, default the fixed
#   cache train_cache; refresh_study = one refreshed generation), AUG (--augment default; use --no-augment with STUDY=refresh_study
#   as the published refreshed recipe does).
set -euo pipefail
S2=$CAMPAIGN/ours_hc/stage2
PY=$PY
NAME=$1; EPOCHS=$2; STEPS=$3; shift 3
OUT=$CAMPAIGN/ours_hc/stage2/D_hydra/tracer_runs/$NAME
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1} OMP_NUM_THREADS=4 DEEPSTARNOODLES_ROOT=$DSN_REPO
mkdir -p $(dirname $OUT)
( while true; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $OUT.gpu_mem.log 2>/dev/null; sleep 10; done ) &
SAMPLER=$!
trap "kill $SAMPLER 2>/dev/null || true" EXIT
/usr/bin/time -v taskset -c ${CPUS:-36-47} $PY $S2/scripts/train_noodle_tracer.py \
  --study-root ${STUDY:-$S2/train_cache} --validation-study-root $S2/train_cache \
  --out-dir $OUT --device cuda:0 --seed ${SEED:-20261120} \
  --init-checkpoint $DSN_REPO/MODELS/tracer.pt \
  --normalization-json $S2/scripts/noodle_tracer_published_normalization.json \
  --epochs $EPOCHS --lr-decay-epochs $EPOCHS --steps-per-epoch $STEPS --warmup-epochs 0 \
  --lr 3e-5 --min-lr 3e-5 --rollout-probability 0.3 --rollout-from-start \
  --batch-size 1 --num-workers 4 --context-mode single --hidden-size 128 \
  --pretrained-rgb --freeze-rgb ${AUG:---augment} --amp "$@"
