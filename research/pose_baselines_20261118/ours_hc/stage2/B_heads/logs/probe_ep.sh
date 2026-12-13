#!/bin/bash
cd $CAMPAIGN/ours_hc/stage2/B_heads
export CUDA_VISIBLE_DEVICES=0
PY=$PY
HD=$DSN_REPO/RUNS/noodle_final_20261026/inputs_node1_gru_pilot_s0_v1/results/stages/hydra_seed0/attempt_001/hydra/full10ch_20261027_043252
for e in 010 020 040 070; do
  HB_HYDRA=$HD/epoch_$e.pt taskset -c 12-21,25,27 $PY collect.py --source "aug:cj" --limit 256 --out "data/probe/ep$e.pkl" > logs/probe_ep$e.log 2>&1
  $PY analysis/stats.py "data/probe/ep$e.pkl"
done
