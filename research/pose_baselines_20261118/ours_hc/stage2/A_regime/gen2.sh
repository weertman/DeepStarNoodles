#!/bin/bash
# usage: gen.sh CYCLE [extra args e.g. --limit 300]; env DEG_LEVEL, CPUS
export DEEPSTARNOODLES_ROOT=$DSN_REPO CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 DEG_LEVEL=${DEG_LEVEL:-1.0}
A=$CAMPAIGN/ours_hc/stage2/A_regime
C=$1; shift
/usr/bin/time -v taskset -c ${CPUS:-30-41} $PY $A/scripts/${GEN:-gen_degraded.py} \
  --study-root ${STUDY:-$A/deg_study} --checkpoint $DSN_REPO/MODELS/hydra.pt \
  --normalization-json $A/../scripts/noodle_tracer_published_normalization.json \
  --cycle $C --seed 20261120 --device cuda:0 --batch-size 4 --cpu-workers 10 "$@"
