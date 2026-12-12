#!/usr/bin/env bash
# Round 9: two-member soups with e10 (which fine-tune adds the gain in soup(e10, e12, e13)).
cd /workspace/pb/methods/keypoint_rcnn; R=runs; P=venv/bin/python; E10=$R/e10_K12_s512_bs4_ep32_photo2_kpx10_x101/last.pt
$P code/soup.py runs/r9_soup/s_e10e12.pt $E10 $R/e12_ft_e10_ep16_lr002/last.pt
$P code/soup.py runs/r9_soup/s_e10e13.pt $E10 $R/e13_ft_e10_ep16_lr002_zoom15/last.pt
for s in s_e10e12 s_e10e13; do
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $P code/dump_cands.py runs/r9_soup/$s.pt runs/r9_soup/cands4_$s.pt 0.3 6 4 0.2 4
done
echo soup2 done
