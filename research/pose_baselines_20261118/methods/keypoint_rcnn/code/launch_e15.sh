#!/usr/bin/env bash
# Round 9 (last): e15 = K 16 fine-tune of e13 (e10 + 16-epoch warm restart with zoom-out), 6 epochs, zoom-out kept,
# then post_eval. Hypothesis: e13's zoom-out (+0.005 in-training at epoch 8 vs e12) and e14's K 16 are independent
# changes; this combines them in the time left (launched before both readouts are in; killed if e14 shows K 16 hurts).
# Starts once e13's post_eval has finished its GPU dump (raw_v3.pt written), so my GPU use stays < 11 GB.
cd /workspace/pb/methods/keypoint_rcnn
P=runs/e13_ft_e10_ep16_lr002_zoom15
until [ -f $P/raw_v3.pt ]; do sleep 30; done
E=e15_ft_e13_K16_ep6_lr002_zoom15
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True venv/bin/python code/train.py --exp $E --backbone resnext101_32x8d \
  --resume $P/last.pt --K 16 --epochs 6 --bs 4 --lr 0.002 --warmup 300 --box_batch 256 --photo 2 --kp_expand 0,0.1 \
  --zoom_p 0.15 --zoom_lo 0.4 --mem_frac 0.22 --eval_bs 2 --workers 3 --eval_every 6 > runs/e15.out 2>&1
grep -q "^done" runs/$E/log.txt && MF=0.10 bash code/post_eval.sh runs/$E > runs/$E/post_eval.log 2>&1
