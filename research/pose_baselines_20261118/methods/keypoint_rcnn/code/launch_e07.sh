#!/usr/bin/env bash
# Round 4: start e07 once e04's post_eval has finished its GPU dump (keeps my GPU share < 11 GB).
cd /workspace/pb/methods/keypoint_rcnn
until [ -f runs/e04_K12_s512_bs4_ep32/raw_v3.pt ]; do sleep 60; done
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True venv/bin/python code/train.py --exp e07_K12_s512_bs4_ep24_photo2_roi28 \
  --K 12 --epochs 24 --bs 4 --lr 0.005 --warmup 1000 --box_batch 256 --photo 2 --kp_roi 28 --mem_frac 0.18 --eval_bs 4 --workers 4 \
  --eval_every 8 > runs/e07.out 2>&1
bash code/post_eval.sh runs/e07_K12_s512_bs4_ep24_photo2_roi28 > runs/e07_K12_s512_bs4_ep24_photo2_roi28/post_eval.log 2>&1
