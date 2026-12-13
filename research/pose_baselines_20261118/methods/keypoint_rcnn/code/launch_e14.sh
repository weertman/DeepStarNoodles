#!/usr/bin/env bash
# Round 8: e14 = fine-tune of e10's epoch-32 weights to K = 16 keypoints (keypoint deconv channels interpolated in arc
# length, common.load_resume), e12 recipe (peak lr 0.002, warmup 300, fresh cosine), 12 epochs, then post_eval.
# Hypothesis: K was never climbed (always 12); 16 keypoints give a denser centreline target / polyline on long or curved
# arms. Starts after round 8's end-to-end checks (tmux r8) so my GPU use stays < 11 GB (with e13 5.5 GB).
cd /workspace/pb/methods/keypoint_rcnn
until grep -q "e2e done" runs/r8_ens_vote.log 2>/dev/null || ! tmux has-session -t r8 2>/dev/null; do sleep 60; done
P=runs/e10_K12_s512_bs4_ep32_photo2_kpx10_x101
E=e14_ft_e10_K16_ep12_lr002
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True venv/bin/python code/train.py --exp $E --backbone resnext101_32x8d \
  --resume $P/ep32.pt --K 16 --epochs 12 --bs 4 --lr 0.002 --warmup 300 --box_batch 256 --photo 2 --kp_expand 0,0.1 \
  --mem_frac 0.22 --eval_bs 2 --workers 3 --eval_every 6 > runs/e14.out 2>&1
grep -q "^done" runs/$E/log.txt && MF=0.10 bash code/post_eval.sh runs/$E > runs/$E/post_eval.log 2>&1
