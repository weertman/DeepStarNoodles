#!/bin/bash
# usage: code/launch.sh NAME args...   (GPU0, CPUs 36-47, log in logs/NAME.log)
T=$CAMPAIGN/ours_hc/tiphead
NAME=$1; shift
cd $T/code
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup taskset -c 36-47 \
  $PY train_tip.py --name $NAME "$@" > $T/logs/$NAME.log 2>&1 &
echo $! > $T/logs/$NAME.pid
