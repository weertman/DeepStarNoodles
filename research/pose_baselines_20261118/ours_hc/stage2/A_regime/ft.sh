#!/bin/bash
# A_regime fine-tune launcher (copy of stage2/finetune.sh, runs A_regime/scripts/train_regime.py).
# usage: ft.sh NAME EPOCHS STEPS [extra trainer args...]   env: STUDY (default refresh_study), AUG (default --no-augment),
#   CPUS (default 0-11), LR (default 3e-5), INIT (default MODELS/tracer.pt), SEED (default 20261120)
set -euo pipefail
S2=$CAMPAIGN/ours_hc/stage2
A=$S2/A_regime
PY=$PY
NAME=$1; EPOCHS=$2; STEPS=$3; shift 3
OUT=$A/runs/$NAME
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 DEEPSTARNOODLES_ROOT=$DSN_REPO
LR=${LR:-3e-5}
/usr/bin/time -v taskset -c ${CPUS:-0-11} $PY $A/scripts/train_regime.py \
  --study-root ${STUDY:-$S2/refresh_study} --validation-study-root $S2/train_cache \
  --out-dir $OUT --device cuda:0 --seed ${SEED:-20261120} \
  --init-checkpoint ${INIT:-$DSN_REPO/MODELS/tracer.pt} \
  --normalization-json $S2/scripts/noodle_tracer_published_normalization.json \
  --epochs $EPOCHS --lr-decay-epochs $EPOCHS --steps-per-epoch $STEPS --warmup-epochs 0 \
  --lr $LR --min-lr ${MINLR:-$LR} --rollout-probability ${ROLL:-0.3} --rollout-from-start \
  --batch-size 1 --num-workers 4 --context-mode single --hidden-size 128 \
  --pretrained-rgb --freeze-rgb ${AUG:---no-augment} --amp "$@"
