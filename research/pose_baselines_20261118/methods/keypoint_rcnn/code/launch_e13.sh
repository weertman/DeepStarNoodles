#!/usr/bin/env bash
# Round 7: e13 = e12 (warm-restart fine-tune of e10's epoch-32 weights, peak lr 0.002, 16 epochs) + zoom-out augmentation
# (p 0.15, scale 0.4-0.85, random shift). Clean pair with e12. Hypothesis: small stars at the frame edge (6 val crops,
# 72 arms, F1 0.00-0.24) are missed because training never shows stars below ~0.86x the usual crop scale.
cd /workspace/pb/methods/keypoint_rcnn
P=runs/e10_K12_s512_bs4_ep32_photo2_kpx10_x101
E=e13_ft_e10_ep16_lr002_zoom15
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True venv/bin/python code/train.py --exp $E --backbone resnext101_32x8d \
  --resume $P/ep32.pt --K 12 --epochs 16 --bs 4 --lr 0.002 --warmup 300 --box_batch 256 --photo 2 --kp_expand 0,0.1 \
  --zoom_p 0.15 --zoom_lo 0.4 --mem_frac 0.22 --eval_bs 2 --workers 3 --eval_every 8 > runs/e13.out 2>&1
grep -q "^done" runs/$E/log.txt && bash code/post_eval.sh runs/$E > runs/$E/post_eval.log 2>&1
