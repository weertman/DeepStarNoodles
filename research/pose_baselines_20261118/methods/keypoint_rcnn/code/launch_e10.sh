#!/usr/bin/env bash
# Round 5: e08 recipe (photo2 + kp RoI expansion 0.1, 32 ep) with an ImageNet ResNeXt-101 32x8d body (torchvision weights), then post_eval.
cd /workspace/pb/methods/keypoint_rcnn
E=e10_K12_s512_bs4_ep32_photo2_kpx10_x101
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True venv/bin/python code/train.py --exp $E --backbone resnext101_32x8d \
  --K 12 --epochs 32 --bs 4 --lr 0.005 --warmup 1000 --box_batch 256 --photo 2 --kp_expand 0,0.1 --mem_frac 0.24 --eval_bs 4 --workers 3 \
  --eval_every 8 > runs/e10.out 2>&1
grep -q "^done" runs/$E/log.txt && bash code/post_eval.sh runs/$E > runs/$E/post_eval.log 2>&1
