#!/usr/bin/env bash
# Round 9: model soups of e10's fine-tunes, 4-view candidate dumps for local fuse-6 + vote readout.
cd /workspace/pb/methods/keypoint_rcnn; mkdir -p runs/r9_soup; R=runs
P=venv/bin/python
$P code/soup.py runs/r9_soup/s_e12e13.pt $R/e12_ft_e10_ep16_lr002/last.pt $R/e13_ft_e10_ep16_lr002_zoom15/last.pt
$P code/soup.py runs/r9_soup/s_e10e12e13.pt $R/e10_K12_s512_bs4_ep32_photo2_kpx10_x101/last.pt $R/e12_ft_e10_ep16_lr002/last.pt $R/e13_ft_e10_ep16_lr002_zoom15/last.pt
$P code/soup.py runs/r9_soup/s_e14e15.pt $R/e14_ft_e10_K16_ep12_lr002/last.pt $R/e15_ft_e13_K16_ep6_lr002_zoom15/last.pt
for s in s_e12e13 s_e10e12e13 s_e14e15; do
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $P code/dump_cands.py runs/r9_soup/$s.pt runs/r9_soup/cands4_$s.pt 0.3 6 4 0.2 4
done
echo soups done
