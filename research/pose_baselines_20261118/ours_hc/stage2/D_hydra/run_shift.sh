#!/bin/bash
# H29: shift x D4 TTA. usage: run_shift.sh HYDRA OUTNAME SHIFTS
D=$CAMPAIGN/ours_hc/stage2/D_hydra; cd $D
PY=$PY
for s in val train1000; do
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-11 $PY tta_cache2.py --hydra $1 --split $s --out caches/$2/$s --shifts "$3" --batch 4
done
