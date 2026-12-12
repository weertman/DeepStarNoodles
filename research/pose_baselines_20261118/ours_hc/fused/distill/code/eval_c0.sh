#!/bin/bash
D=$CAMPAIGN/ours_hc/fused/distill
for ep in 070 080; do bash $D/code/evalrun.sh $D/runs/c0_control/ep$ep.pt $D/runs/c0_control/ep$ep; done
for ep in 060 070 080; do bash $D/code/by8.sh $D/runs/c0_control/ep$ep; done
cd $D/code && CUDA_VISIBLE_DEVICES=1 taskset -c 24-35 $PY evaluate.py --ckpt $D/runs/c0_control/ep080.pt --quick --out $D/runs/c0_control/dense_ep080.json > $D/runs/c0_control/dense_ep080.log 2>&1
echo c0 evals done $(date)
