#!/bin/bash
# Round-1 leftover: when H3 / H4 end, evaluate each (evalvar sweep + harness at the sum-chosen point, evaluate.py dense / oracle).
cd $CAMPAIGN/ours_hc/fused/ssl/code
PY=$PY
for r in h3_b_hydra_ep40 h4_s_lvd_ep40; do
  R=../runs/$r
  while kill -0 $(cat $R/pid) 2>/dev/null; do sleep 60; done
  [ -f $R/ep040.pt ] || { echo "$r: no ep040.pt"; continue; }
  bash evalrun.sh $PWD/$R/ep040.pt $R/ep040 > $R/evalrun.log 2>&1
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-47 $PY evaluate.py --ckpt $R/ep040.pt --out $R/eval_ep040.json --taus 0.25 --nms_list 0,6 > $R/eval_ep040.log 2>&1
  echo "$r evaluated $(date)"
done
echo chain3 done $(date)
