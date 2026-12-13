#!/usr/bin/env bash
# Round 6: after e09 (R101) has finished training + post_eval: end-to-end check of e09, then
# e11 = e09/e10 recipe (photo2 + kp RoI expansion 0.1, 32 ep) with an ImageNet ResNeXt-101 64x4d body, then post_eval.
cd /workspace/pb/methods/keypoint_rcnn
P=runs/e09_K12_s512_bs4_ep32_photo2_kpx10_r101
until grep -q "post_eval done" $P/post_eval.log 2>/dev/null || ! tmux has-session -t e09 2>/dev/null; do sleep 60; done
grep -q "post_eval done" $P/post_eval.log && bash code/e2e_check.sh $P e09_tta4_v3_ow > runs/e09_e2e.log 2>&1
E=e11_K12_s512_bs4_ep32_photo2_kpx10_x101_64x4d
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True venv/bin/python code/train.py --exp $E --backbone resnext101_64x4d \
  --K 12 --epochs 32 --bs 4 --lr 0.005 --warmup 1000 --box_batch 256 --photo 2 --kp_expand 0,0.1 --mem_frac 0.22 --eval_bs 2 --workers 3 \
  --eval_every 8 > runs/e11.out 2>&1
grep -q "^done" runs/$E/log.txt && bash code/post_eval.sh runs/$E > runs/$E/post_eval.log 2>&1
