#!/bin/bash
# When the TTA-trained tracer (H11) finishes, evaluate it on the ens2_tta8 and tta8 caches.
D=$CAMPAIGN/ours_hc/stage2/D_hydra; cd $D
T=$D/tracer_runs/trtta_g32_1x2000
until grep -q '"stage": "complete"\|"stage": "done"' $T/progress.json 2>/dev/null || ! pgrep -f "out-dir $T" >/dev/null; do sleep 30; done
sleep 30; ls -la $T
for g in ens2_tta8 tta8; do
  CUDA_VISIBLE_DEVICES=0 taskset -c 12-23 $PY eval_d.py --tracer $T/last.pt \
    --name trtta_g32_1x2000_$g --cache-val caches/$g/val --cache-train1000 caches/$g/train1000 --cache-tag $g
done
