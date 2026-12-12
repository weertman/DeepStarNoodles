#!/bin/bash
# usage: run_evals.sh CKPT TAG CPUS "variant1|args" "variant2|args" ...   (sequential, logs/eval_TAG_variant.log)
C=$CAMPAIGN/ours_hc/stage2/C_mutual
CK=$1; TAG=$2; CPUS=$3; shift 3
until [ -f $CK ]; do sleep 20; done; sleep 5
for v in "$@"; do
  N=${v%%|*}; A=${v#*|}
  CUDA_VISIBLE_DEVICES=1 taskset -c $CPUS $PY $C/eval_mutual.py --tracer $CK --name ${TAG}_$N $A > $C/logs/eval_${TAG}_$N.log 2>&1
done
