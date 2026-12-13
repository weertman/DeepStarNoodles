#!/bin/bash
cd $CAMPAIGN/ours_hc/stage2/D_hydra
for s in val train1000; do
  taskset -c 0-11 $PY scripts/combine_caches.py caches/ms4/$s caches/ms100_125_150/$s caches/s175/$s --w 0.75,0.25
  taskset -c 12-23 $PY scripts/combine_caches.py caches/ens3_ms4/$s caches/ens3_ms3/$s caches/s175/$s --w 0.916667,0.083333
  taskset -c 12-23 $PY scripts/mix_channels.py caches/mix4_tta8ch0_9_ms4/$s caches/ens4e120_tta8/$s caches/ens3_ms4/$s --from-a 0,9
done
rm -rf caches/ens3_ms4
export CUDA_VISIBLE_DEVICES=0
taskset -c 0-11 $PY eval_d.py --tracer $DSN_REPO/MODELS/tracer.pt --name pubtracer_ms4 --cache-val caches/ms4/val --cache-train1000 caches/ms4/train1000 --cache-tag ms100_125_150_175 > logs/eval_ms4.log 2>&1 &
taskset -c 12-23 $PY eval_d.py --tracer $DSN_REPO/MODELS/tracer.pt --name pubtracer_mix4_tta8ch0_9_ms4 --cache-val caches/mix4_tta8ch0_9_ms4/val --cache-train1000 caches/mix4_tta8ch0_9_ms4/train1000 --cache-tag mix4_tta8ch0_9_ms4 > logs/eval_mix4_ms4.log 2>&1
wait
