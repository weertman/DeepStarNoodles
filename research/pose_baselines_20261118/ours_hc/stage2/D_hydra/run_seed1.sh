#!/bin/bash
cd $CAMPAIGN/ours_hc/stage2/D_hydra
export CUDA_VISIBLE_DEVICES=0
for s in val train1000; do taskset -c 24-35 $PY tta_cache.py --hydra $DSN_REPO/RUNS/noodle_final_20261026/inputs_consumers_seed1_prepare_v1/results/stages/hydra_seed1/attempt_001/hydra/full10ch_20261028_122247/last.pt --split $s --out caches/seed1_tta8/$s; done
for s in val train1000; do $PY scripts/combine_caches.py caches/ens3_tta8/$s caches/tta8/$s caches/seed2_tta8/$s caches/seed1_tta8/$s; done
echo ENS3_TTA8_READY
for s in val train1000; do taskset -c 24-35 $PY tta_cache.py --hydra $DSN_REPO/RUNS/noodle_final_20261026/inputs_consumers_seed1_prepare_v1/results/stages/hydra_seed1/attempt_001/hydra/full10ch_20261028_122247/last.pt --split $s --scales 1.25 --out caches/seed1_s125/$s; taskset -c 24-35 $PY tta_cache.py --hydra $DSN_REPO/RUNS/noodle_final_20261026/inputs_consumers_seed1_prepare_v1/results/stages/hydra_seed1/attempt_001/hydra/full10ch_20261028_122247/last.pt --split $s --scales 1.5 --batch 2 --out caches/seed1_s150/$s; done
echo SEED1_MS_READY
