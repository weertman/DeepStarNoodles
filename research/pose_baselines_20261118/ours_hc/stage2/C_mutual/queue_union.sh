#!/bin/bash
C=$CAMPAIGN/ours_hc/stage2/C_mutual
until grep -q "CHAIN\|Error" $C/logs/eval_m2_p2_r20.log 2>/dev/null; do sleep 15; done
CUDA_VISIBLE_DEVICES=1 taskset -c 42-47 $PY $C/eval_mutual.py --tracer $C/runs/m2_ro05_lr30/last.pt --name m2_union_pub1 --union --pass1 $DSN_REPO/MODELS/tracer.pt > $C/logs/eval_m2_union_pub1.log 2>&1
