#!/bin/bash
# usage: code/arm.sh NAME [eval_seeds args]  -> logs/arm_NAME.log, runs_arm/NAME (published tracer + published Hydra maps)
T=$CAMPAIGN/ours_hc/tiphead
NAME=$1; shift
cd $T/code
CUDA_VISIBLE_DEVICES=0 nohup taskset -c 36-47 $PY eval_seeds.py \
  --tracer $DSN_REPO/MODELS/tracer.pt --name $NAME --threads 6 "$@" > $T/logs/arm_$NAME.log 2>&1 &
