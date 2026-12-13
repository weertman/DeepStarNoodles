#!/bin/bash
# After H2 ends: evaluate it (evalvar sweep + harness at the sum-chosen point; evaluate.py for dense quality / oracle),
# evaluate.py for H1 too, interleaved speed bench (E22 reference, H1, H2; GPU1 shared with H3 and another user's job),
# then launch H4.
cd $CAMPAIGN/ours_hc/fused/ssl/code
PY=$PY
B=$CAMPAIGN
R=../runs/h2_b_lvd_ep40
while kill -0 $(cat $R/pid) 2>/dev/null; do sleep 30; done
bash evalrun.sh $PWD/$R/ep040.pt $R/ep040 > $R/evalrun.log 2>&1
CUDA_VISIBLE_DEVICES=1 taskset -c 32-47 $PY evaluate.py --ckpt $R/ep040.pt --out $R/eval_ep040.json --taus 0.25 --nms_list 0,6 > $R/eval_ep040.log 2>&1
R1=../runs/h1_t_lvd_ep40
CUDA_VISIBLE_DEVICES=1 taskset -c 32-47 $PY evaluate.py --ckpt $R1/ep040.pt --out $R1/eval_ep040.json --taus 0.25 --nms_list 0,6 > $R1/eval_ep040.log 2>&1
for rep in 1 2; do
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-47 $PY $B/harness/run_predictor.py --predictor $B/ours_hc/fused/stage1/code/predictor.py \
    --config $B/ours_hc/fused/stage1/best/config_r3_e22.json --labels $B/data/val.jsonl --bench --batch-sizes 1,16,32 --bench-crops 160 \
    --bench-out ../runs/bench_e22_$rep.json > /dev/null 2>&1
  for r in h1_t_lvd_ep40 h2_b_lvd_ep40; do
    CUDA_VISIBLE_DEVICES=1 taskset -c 32-47 $PY $B/harness/run_predictor.py --predictor $PWD/predictor.py --config ../runs/$r/ep040_config.json \
      --labels $B/data/val.jsonl --bench --batch-sizes 1,16,32 --bench-crops 160 --bench-out ../runs/bench_${r}_$rep.json > /dev/null 2>&1
  done
done
bash launch.sh h4_s_lvd_ep40 --trunk hyb_s --grad_ckpt 1
echo chain2 done $(date)
