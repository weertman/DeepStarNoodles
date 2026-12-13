#!/bin/bash
cd $CAMPAIGN/ours_hc/stage2/D_hydra
export CUDA_VISIBLE_DEVICES=0
for s in val train1000; do
  taskset -c 0-11 $PY tta_cache.py --hydra $DSN_REPO/RUNS/noodle_final_20261026/inputs_node1_seed2_continuation_v1/results/stages/hydra_seed2/attempt_001/hydra/full10ch_20261028_185543/epoch_120.pt --split $s --out caches/s2e120_tta8/$s
  taskset -c 0-11 $PY tta_cache.py --hydra $DSN_REPO/RUNS/noodle_final_20261026/inputs_consumers_seed1_prepare_v1/results/stages/hydra_seed1/attempt_001/hydra/full10ch_20261028_122247/epoch_120.pt --split $s --out caches/s1e120_tta8/$s
  taskset -c 0-11 $PY scripts/combine_caches.py caches/ens6e120_tta8/$s caches/tta8/$s caches/seed2_tta8/$s caches/seed1_tta8/$s caches/s0e120_tta8/$s caches/s2e120_tta8/$s caches/s1e120_tta8/$s
done
echo ENS6_READY
taskset -c 0-11 $PY eval_d.py --tracer $DSN_REPO/MODELS/tracer.pt --name pubtracer_ens6e120_tta8 --cache-val caches/ens6e120_tta8/val --cache-train1000 caches/ens6e120_tta8/train1000 --cache-tag ens6e120_tta8 > logs/eval_ens6e120.log 2>&1
