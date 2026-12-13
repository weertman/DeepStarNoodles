#!/bin/bash
# After H1 ends: evaluate it (evalvar sweep + harness at the sum-chosen point; evaluate.py for dense quality / oracle), then launch H3.
cd $CAMPAIGN/ours_hc/fused/ssl/code
PY=$PY
R=../runs/h1_t_lvd_ep40
while kill -0 $(cat $R/pid) 2>/dev/null; do sleep 30; done
bash evalrun.sh $PWD/$R/ep040.pt $R/ep040 > $R/evalrun.log 2>&1
CUDA_VISIBLE_DEVICES=1 taskset -c 32-47 $PY evaluate.py --ckpt $R/ep040.pt --out $R/eval_ep040.json --taus 0.25 --nms_list 6 > $R/eval_ep040.log 2>&1
bash launch.sh h3_b_hydra_ep40 --trunk hyb_b --trunk_init hydra --grad_ckpt 1
echo chain1 done $(date)
