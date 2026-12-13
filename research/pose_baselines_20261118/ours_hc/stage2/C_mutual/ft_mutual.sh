#!/bin/bash
# C_mutual fine-tune: published tracer + zero-initialised mask channel, one refreshed generation (refresh_study g0031),
# published single-study recipe (lr 3e-5 const, rollout 0.3 from start, batch 1, AMP), unchanged loss.
# usage: ft_mutual.sh NAME EPOCHS STEPS [extra trainer args]   -> C_mutual/runs/NAME
set -euo pipefail
S2=$CAMPAIGN/ours_hc/stage2
C=$S2/C_mutual
PY=$PY
NAME=$1; EPOCHS=$2; STEPS=$3; shift 3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1} OMP_NUM_THREADS=4 DEEPSTARNOODLES_ROOT=$DSN_REPO
mkdir -p $C/logs $C/runs
( while true; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> $C/logs/${NAME}_gpu_mem.log 2>/dev/null; sleep 20; done ) &
SAMPLER=$!
trap "kill $SAMPLER 2>/dev/null || true" EXIT
taskset -c ${CPUS:-36-47} $PY $C/train_mutual.py \
  --study-root ${STUDY:-$S2/refresh_study} --validation-study-root $S2/train_cache \
  --out-dir $C/runs/$NAME --device cuda:0 --seed ${SEED:-20261120} \
  --init-checkpoint $DSN_REPO/MODELS/tracer.pt \
  --normalization-json $S2/scripts/noodle_tracer_published_normalization.json \
  --epochs $EPOCHS --lr-decay-epochs $EPOCHS --steps-per-epoch $STEPS --warmup-epochs 0 \
  --lr 3e-5 --min-lr 3e-5 --rollout-probability 0.3 --rollout-from-start \
  --batch-size 1 --num-workers 4 --context-mode single --hidden-size 128 \
  --pretrained-rgb --freeze-rgb --no-augment --amp "$@"
