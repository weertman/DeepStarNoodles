#!/bin/bash
# Round 2 interleaved speed bench on GPU1 (shared with H6 + H7 trainings and another user's job): E22 reference, H4, H3.
B=$CAMPAIGN
PY=$PY
cd $CAMPAIGN/ours_hc/fused/ssl/code
export CUDA_VISIBLE_DEVICES=1
for rep in 1 2; do
  taskset -c 32-47 $PY $B/harness/run_predictor.py --predictor $B/ours_hc/fused/stage1/best/predictor.py \
    --config $B/ours_hc/fused/stage1/best/config_r3_e22.json --labels $B/data/val.jsonl --bench --batch-sizes 1,16,32 --bench-crops 160 \
    --bench-out ../runs/bench_r2_e22_$rep.json > /dev/null 2>&1
  for r in h4_s_lvd_ep40 h3_b_hydra_ep40; do
    taskset -c 32-47 $PY $B/harness/run_predictor.py --predictor $PWD/predictor.py --config ../runs/$r/ep040_config.json \
      --labels $B/data/val.jsonl --bench --batch-sizes 1,16,32 --bench-crops 160 --bench-out ../runs/bench_r2_${r}_$rep.json > /dev/null 2>&1
  done
done
echo bench2 done $(date)
