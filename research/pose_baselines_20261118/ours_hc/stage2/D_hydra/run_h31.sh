#!/bin/bash
cd $CAMPAIGN/ours_hc/stage2/D_hydra; PY=$PY
CUDA_VISIBLE_DEVICES=0 taskset -c 0-11 $PY tta_cache.py --hydra hydra_runs/ftA_sharp/full10ch_20261120_175645/epoch_002.pt --split val --out caches/ftAe2_tta8/val --batch 4
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 taskset -c 0-11 $PY eval_d.py --tracer $DSN_REPO/MODELS/tracer.pt --hydra hydra_runs/ftA_sharp/full10ch_20261120_175645/epoch_002.pt --name H31_ftAe2_tta8_fitpub --cache-val caches/ftAe2_tta8/val --cache-train1000 caches/tta8/train1000 --cache-tag ftAe2_tta8_val+pubtta8_train1000
