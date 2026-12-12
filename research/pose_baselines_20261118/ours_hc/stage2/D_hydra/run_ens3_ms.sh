#!/bin/bash
cd $CAMPAIGN/ours_hc/stage2/D_hydra
for s in val train1000; do taskset -c 0-11 $PY scripts/combine_caches.py caches/ens3_ms3/$s caches/ms100_125_150/$s caches/seed2_tta8/$s caches/seed2_s125/$s caches/seed2_s150/$s caches/seed1_tta8/$s caches/seed1_s125/$s caches/seed1_s150/$s --w 0.333334,0.111111,0.111111,0.111111,0.111111,0.111111,0.111111; taskset -c 0-11 $PY scripts/mix_channels.py caches/mix3_tta8ch0_9_ms3/$s caches/ens3_tta8/$s caches/ens3_ms3/$s --from-a 0,9; done
export CUDA_VISIBLE_DEVICES=0
taskset -c 12-23 $PY eval_d.py --tracer $DSN_REPO/MODELS/tracer.pt --name pubtracer_mix3_tta8ch0_9_ms3 --cache-val caches/mix3_tta8ch0_9_ms3/val --cache-train1000 caches/mix3_tta8ch0_9_ms3/train1000 --cache-tag mix3_tta8ch0_9_ms3 > logs/eval_mix3.log 2>&1 &
taskset -c 0-11 $PY eval_d.py --tracer $DSN_REPO/MODELS/tracer.pt --name pubtracer_ens3_ms3 --cache-val caches/ens3_ms3/val --cache-train1000 caches/ens3_ms3/train1000 --cache-tag ens3_ms3 > logs/eval_ens3_ms3.log 2>&1
wait
