#!/bin/bash
# Round 3 chain. Tests the "under-trained at 40 epochs" reading (H4 / H3 monitors still rising at ep 40) with warm-restart
# continuations: 16 more epochs at 0.3x the lr (head 1.2e-4, DINO 1.8e-5 with stage decay 0.8, neck 6e-5), 100-step warm-up,
# cosine to 3%, fresh EMA. One change each vs its parent: more training steps.
#   H8 = H4 (ConvNeXt-S, LVD) ep040 + 16 ep   -- launched when chain5 has evaluated H6 (only H7 then trains)
#   H9 = H3 (ConvNeXt-B, Hydra init) ep040 + 16 ep -- launched when chain5 is done (H7 evaluated)
# Benches (only one training running): H6 + E22 before H8's launch, H7 + E22 before H9's launch. Then evaluate H8 / H9.
cd $CAMPAIGN/ours_hc/fused/ssl/code
PY=$PY
B=$CAMPAIGN
R=../runs
FT="--epochs 16 --lr 1.2e-4 --lr_bb 1.8e-5 --lr_neck 6e-5 --warm 100"
bench () {  # bench <run> <tag>
  taskset -c 32-47 $PY $B/harness/run_predictor.py --predictor $B/ours_hc/fused/stage1/best/predictor.py \
    --config $B/ours_hc/fused/stage1/best/config_r3_e22.json --labels $B/data/val.jsonl --bench --batch-sizes 1,16,32 --bench-crops 160 \
    --bench-out $R/bench_r3_e22_$2.json > /dev/null 2>&1
  taskset -c 32-47 $PY $B/harness/run_predictor.py --predictor $PWD/predictor.py --config $R/$1/ep040_config.json \
    --labels $B/data/val.jsonl --bench --batch-sizes 1,16,32 --bench-crops 160 --bench-out $R/bench_r3_$1.json > /dev/null 2>&1
  echo "bench $1 done $(date)"
}
guard () {  # guard <run>
  sleep 300; u=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); echo "$1 launched; GPU1 used $u MiB $(date)"
  if [ "$u" -gt 47600 ]; then kill $(cat $R/$1/pid); echo "$1 KILLED by memory guard ($u MiB)"; fi
}
export CUDA_VISIBLE_DEVICES=1
until grep -q "h6_t_lvd_640 evaluated\|h6_t_lvd_640: no ep040" $R/chain5.log; do sleep 60; done
[ -f $R/h6_t_lvd_640/ep040_config.json ] && bench h6_t_lvd_640 a
H8=h8_s_lvd_ft16
bash launch.sh $H8 --trunk hyb_s --grad_ckpt 1 --init $PWD/$R/h4_s_lvd_ep40/ep040.pt $FT
guard $H8
until grep -q "chain5 done" $R/chain5.log; do sleep 60; done
[ -f $R/h7_b_hydra_640/ep040_config.json ] && bench h7_b_hydra_640 b
H9=h9_b_hydra_ft16
bash launch.sh $H9 --trunk hyb_b --trunk_init hydra --grad_ckpt 1 --init $PWD/$R/h3_b_hydra_ep40/ep040.pt $FT
guard $H9
for r in $H8 $H9; do
  while kill -0 $(cat $R/$r/pid) 2>/dev/null; do sleep 60; done
  [ -f $R/$r/ep016.pt ] || { echo "$r: no ep016.pt"; continue; }
  bash evalrun.sh $PWD/$R/$r/ep016.pt $R/$r/ep016 > $R/$r/evalrun.log 2>&1
  taskset -c 32-47 $PY evaluate.py --ckpt $R/$r/ep016.pt --out $R/$r/eval_ep016.json --taus 0.25 --nms_list 0,6 > $R/$r/eval_ep016.log 2>&1
  echo "$r evaluated $(date)"
done
echo chain6 done $(date)
