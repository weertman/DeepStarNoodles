#!/bin/bash
cd $CAMPAIGN/ours_hc/stage2/D_hydra
export CUDA_VISIBLE_DEVICES=0
i=0
for H in $DSN_REPO/RUNS/noodle_final_20261026/inputs_node1_seed2_continuation_v1/results/stages/hydra_seed0/attempt_001/hydra/full10ch_20261027_043252/epoch_040.pt $DSN_REPO/RUNS/noodle_final_20261026/inputs_node1_seed2_continuation_v1/results/stages/hydra_seed2/attempt_001/hydra/full10ch_20261028_185543/epoch_040.pt $DSN_REPO/RUNS/noodle_final_20261026/inputs_consumers_seed1_prepare_v1/results/stages/hydra_seed1/attempt_001/hydra/full10ch_20261028_122247/epoch_040.pt; do
  taskset -c 24-35 $PY tta_cache.py --hydra $H --split train1000 --out caches/e40_m$i/train1000; i=$((i+1))
done
taskset -c 24-35 $PY scripts/combine_caches.py caches/ens3e40_tta8/train1000 caches/e40_m0/train1000 caches/e40_m1/train1000 caches/e40_m2/train1000
echo E40_READY
