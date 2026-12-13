#!/bin/bash
# Round 4 chain (replaces chain6, stopped while it waited for chain5; chain6 had already launched H8).
# Same hypothesis as chain6 (the SSL hybrids are under-trained at 40 epochs; test = 16-epoch warm-restart continuation at
# 0.3x every lr, 100-step warm-up, fresh EMA). Change vs chain6: the Base continuation starts from the better Base parent.
# H7 (B Hydra-init at 640) ended with a no-NMS monitor of 0.8067 / 0.6398 vs H3's 0.8032 / 0.6219, so if H7's harness sum
# (F1@8 + F1@4) beats H3's (1.4355), H9 = H7 ep040 + 16 ep at 640 (h9_b_hydra640_ft16); else H9 = H3 ep040 + 16 ep at 512
# (h9_b_hydra_ft16, chain6's plan). One change vs its parent either way: more training steps.
cd $CAMPAIGN/ours_hc/fused/ssl/code
PY=$PY
B=$CAMPAIGN
R=../runs
FT="--epochs 16 --lr 1.2e-4 --lr_bb 1.8e-5 --lr_neck 6e-5 --warm 100"
bench () {  # bench <run> <tag>
  taskset -c 32-47 $PY $B/harness/run_predictor.py --predictor $B/ours_hc/fused/stage1/best/predictor.py \
    --config $B/ours_hc/fused/stage1/best/config_r3_e22.json --labels $B/data/val.jsonl --bench --batch-sizes 1,16,32 --bench-crops 160 \
    --bench-out $R/bench_r4_e22_$2.json > /dev/null 2>&1
  taskset -c 32-47 $PY $B/harness/run_predictor.py --predictor $PWD/predictor.py --config $R/$1/ep040_config.json \
    --labels $B/data/val.jsonl --bench --batch-sizes 1,16,32 --bench-crops 160 --bench-out $R/bench_r4_$1.json > /dev/null 2>&1
  echo "bench $1 done $(date)"
}
guard () {  # guard <run>
  sleep 300; u=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); echo "$1 launched; GPU1 used $u MiB $(date)"
  if [ "$u" -gt 47600 ]; then kill $(cat $R/$1/pid); echo "$1 KILLED by memory guard ($u MiB)"; fi
}
export CUDA_VISIBLE_DEVICES=1
until grep -q "chain5 done" $R/chain5.log; do sleep 60; done
[ -f $R/h7_b_hydra_640/ep040_config.json ] && bench h7_b_hydra_640 b
s7=$($PY -c "import json; t=json.load(open('$R/h7_b_hydra_640/ep040_tols.json')); print(t['f1_8']+t['f1_4'])" 2>/dev/null || echo 0)
if $PY -c "import sys; sys.exit(0 if float('$s7') > 1.4355 else 1)"; then
  H9=h9_b_hydra640_ft16
  echo "H7 harness sum $s7 > H3 1.4355: H9 = H7 + 16 ep at 640 ($(date))"
  bash launch.sh $H9 --trunk hyb_b --trunk_init hydra --dinsize 640 --grad_ckpt 2 --init $PWD/$R/h7_b_hydra_640/ep040.pt $FT
else
  H9=h9_b_hydra_ft16
  echo "H7 harness sum $s7 <= H3 1.4355: H9 = H3 + 16 ep at 512 ($(date))"
  bash launch.sh $H9 --trunk hyb_b --trunk_init hydra --grad_ckpt 1 --init $PWD/$R/h3_b_hydra_ep40/ep040.pt $FT
fi
guard $H9
for r in h8_s_lvd_ft16 $H9; do
  while kill -0 $(cat $R/$r/pid) 2>/dev/null; do sleep 60; done
  [ -f $R/$r/ep016.pt ] || { echo "$r: no ep016.pt"; continue; }
  bash evalrun.sh $PWD/$R/$r/ep016.pt $R/$r/ep016 > $R/$r/evalrun.log 2>&1
  taskset -c 32-47 $PY evaluate.py --ckpt $R/$r/ep016.pt --out $R/$r/eval_ep016.json --taus 0.25 --nms_list 0,6 > $R/$r/eval_ep016.log 2>&1
  echo "$r evaluated $(date)"
done
echo chain7 done $(date)
