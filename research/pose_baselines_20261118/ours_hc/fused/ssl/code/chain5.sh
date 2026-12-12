#!/bin/bash
# Round 2 chain (replaces chain4, whose H7 launch OOMed at step 0 because checkpoint_sequential left stages 0 / 3
# un-checkpointed; H7 was relaunched by hand at 21:33 with per-block checkpointing). When chain3 has evaluated H4:
# launch H6 = Tiny LVD at 640 input (one change vs H1), memory guard, then evaluate H6 / H7 when they end.
cd $CAMPAIGN/ours_hc/fused/ssl/code
PY=$PY
R=../runs
until grep -q "chain3 done" $R/chain3.log; do sleep 60; done
H6=h6_t_lvd_640
bash launch.sh $H6 --trunk hyb_t --dinsize 640 --grad_ckpt 2
sleep 300; u=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); echo "$H6 launched; GPU1 used $u MiB $(date)"
if [ "$u" -gt 47600 ]; then kill $(cat $R/$H6/pid); echo "$H6 KILLED by memory guard ($u MiB)"; fi
for r in $H6 h7_b_hydra_640; do
  while kill -0 $(cat $R/$r/pid) 2>/dev/null; do sleep 60; done
  [ -f $R/$r/ep040.pt ] || { echo "$r: no ep040.pt"; continue; }
  bash evalrun.sh $PWD/$R/$r/ep040.pt $R/$r/ep040 > $R/$r/evalrun.log 2>&1
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-47 $PY evaluate.py --ckpt $R/$r/ep040.pt --out $R/$r/eval_ep040.json --taus 0.25 --nms_list 0,6 > $R/$r/eval_ep040.log 2>&1
  echo "$r evaluated $(date)"
done
echo chain5 done $(date)
