#!/bin/bash
# Round 2 chain. Resolution test (input 640 instead of 512; the 512 input gives 4 px stride-4 cells vs 3.2 px for the
# YOLO-trunk nets at 640, the suspected cost at 4 px). Activation checkpointing of all DINO stages (--grad_ckpt 2, memory
# only, same math) so 640 fits beside the running jobs.
#  1. when H3 ends and chain3 has evaluated it: H7 = Base, init = whichever of H3 (hydra) / H2 (lvd) has the higher harness
#     F1@8 + F1@4, --dinsize 640 (one change vs that run).
#  2. when H4 ends and chain3 has evaluated it: H6 = Tiny LVD, --dinsize 640 (one change vs H1).
#  Memory guard: 5 min after each launch, if GPU1 total use > 47.6 GB (of 48), kill the new job (protects the other user's job).
#  3. evaluate H6 / H7 when they end (evalrun.sh + evaluate.py).
cd $CAMPAIGN/ours_hc/fused/ssl/code
PY=$PY
R=../runs
waitev() { while kill -0 $(cat $R/$1/pid) 2>/dev/null; do sleep 60; done; until grep -q "$1 evaluated" $R/chain3.log 2>/dev/null || ! pgrep -f "bash chain3.sh" > /dev/null; do sleep 60; done; }
guard() { sleep 300; u=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); echo "$1 launched; GPU1 used $u MiB $(date)"
  if [ "$u" -gt 47600 ]; then kill $(cat $R/$1/pid); echo "$1 KILLED by memory guard ($u MiB)"; fi; }
waitev h3_b_hydra_ep40
INIT=$($PY - <<'EOF'
import json
s = lambda r: (lambda d: d["f1_8"] + d["f1_4"])(json.load(open(f"../runs/{r}/ep040_tols.json")))
try:
    print("hydra" if s("h3_b_hydra_ep40") > s("h2_b_lvd_ep40") else "lvd")
except Exception:
    print("hydra")
EOF
)
H7=h7_b_${INIT}_640
echo "H7 init $INIT -> $H7 $(date)"
bash launch.sh $H7 --trunk hyb_b --trunk_init $INIT --dinsize 640 --grad_ckpt 2
guard $H7
waitev h4_s_lvd_ep40
H6=h6_t_lvd_640
bash launch.sh $H6 --trunk hyb_t --dinsize 640 --grad_ckpt 2
guard $H6
for r in $H6 $H7; do
  while kill -0 $(cat $R/$r/pid) 2>/dev/null; do sleep 60; done
  [ -f $R/$r/ep040.pt ] || { echo "$r: no ep040.pt"; continue; }
  bash evalrun.sh $PWD/$R/$r/ep040.pt $R/$r/ep040 > $R/$r/evalrun.log 2>&1
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-47 $PY evaluate.py --ckpt $R/$r/ep040.pt --out $R/$r/eval_ep040.json --taus 0.25 --nms_list 0,6 > $R/$r/eval_ep040.log 2>&1
  echo "$r evaluated $(date)"
done
echo chain4 done $(date)
