#!/bin/bash
# Base-version candidate sweep: one process per single trained model, 4 at a time (pose-a, < 11 GB total).
cd /workspace/pb
R=/workspace/pb/methods/keypoint_rcnn/runs; O=methods/keypoint_rcnn/final/base_sweep; mkdir -p $O
export OMP_NUM_THREADS=1 R O
printf '%s\n' e12:e12_ft_e10_ep16_lr002 e10:e10_K12_s512_bs4_ep32_photo2_kpx10_x101 e14:e14_ft_e10_K16_ep12_lr002 \
  e15:e15_ft_e13_K16_ep6_lr002_zoom15 e13:e13_ft_e10_ep16_lr002_zoom15 e16:e16_ft_e10_ep5_lr002_s1 \
  e17:e17_ft_e10_ep5_lr002_zoom15_s2 e09:e09_K12_s512_bs4_ep32_photo2_kpx10_r101 |
  xargs -P 4 -I{} bash -c 'spec={}; t=${spec%%:*}; d=${spec#*:}; methods/keypoint_rcnn/venv/bin/python methods/keypoint_rcnn/final/sweep_base.py --ckpt $R/$d/last.pt --out $O/$t.json > $O/$t.log 2>&1'
echo ALLDONE > $O/done
