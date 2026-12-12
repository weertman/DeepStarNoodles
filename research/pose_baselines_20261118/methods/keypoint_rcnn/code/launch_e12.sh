#!/usr/bin/env bash
# Round 7 (orchestrator round 4): after e10 (X101 32x8d) has finished training + post_eval:
#  1. end-to-end check of e10;  2. 8-view (D4: flips x transpose) candidate dumps of e10 and e09 for the TTA test;
#  3. e12 = warm-restart fine-tune of e10's last.pt: same recipe, fresh cosine cycle, peak lr 0.002, 16 more epochs
#     (48 in total), then post_eval. Hypothesis: the deep models' val F1 was still rising at epoch 32 (e09 0.739 -> 0.749).
cd /workspace/pb/methods/keypoint_rcnn
P=runs/e10_K12_s512_bs4_ep32_photo2_kpx10_x101
until grep -q "post_eval done" $P/post_eval.log 2>/dev/null || ! tmux has-session -t e10 2>/dev/null; do sleep 60; done
grep -q "post_eval done" $P/post_eval.log && bash code/e2e_check.sh $P e10_tta4_v3_ow > runs/e10_e2e.log 2>&1
for R in $P runs/e09_K12_s512_bs4_ep32_photo2_kpx10_r101; do
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True venv/bin/python code/dump_cands.py $R/last.pt $R/cands8.pt 0.3 6 4 0.12 8 > $R/dump8.log 2>&1
done
cp $P/last.pt $P/ep32.pt
E=e12_ft_e10_ep16_lr002
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True venv/bin/python code/train.py --exp $E --backbone resnext101_32x8d \
  --resume $P/ep32.pt --K 12 --epochs 16 --bs 4 --lr 0.002 --warmup 300 --box_batch 256 --photo 2 --kp_expand 0,0.1 \
  --mem_frac 0.22 --eval_bs 2 --workers 3 --eval_every 8 > runs/e12.out 2>&1
grep -q "^done" runs/$E/log.txt && bash code/post_eval.sh runs/$E > runs/$E/post_eval.log 2>&1
