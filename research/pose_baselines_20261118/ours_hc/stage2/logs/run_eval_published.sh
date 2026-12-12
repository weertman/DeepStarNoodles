#!/bin/bash
cd $CAMPAIGN/ours_hc/stage2
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=12 /usr/bin/time -v taskset -c 36-47 $PY eval_tracer.py --tracer $DSN_REPO/MODELS/tracer.pt --name published_refit
