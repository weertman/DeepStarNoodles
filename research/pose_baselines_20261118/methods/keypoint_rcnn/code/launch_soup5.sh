#!/usr/bin/env bash
# Round 9: 5-model soups (e10, e12, e13 at K 12; e14, e15 at K 16), heads interpolated to K 12 or to K 16.
cd /workspace/pb/methods/keypoint_rcnn; R=runs; P=venv/bin/python
L="$R/e10_K12_s512_bs4_ep32_photo2_kpx10_x101/last.pt $R/e12_ft_e10_ep16_lr002/last.pt $R/e13_ft_e10_ep16_lr002_zoom15/last.pt $R/e14_ft_e10_K16_ep12_lr002/last.pt $R/e15_ft_e13_K16_ep6_lr002_zoom15/last.pt"
$P code/soup.py runs/r9_soup/s5_K12.pt $L --K 12
$P code/soup.py runs/r9_soup/s5_K16.pt $(echo $L | awk '{print $4, $1, $2, $3, $5}') --K 16
for s in s5_K12 s5_K16; do
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $P code/dump_cands.py runs/r9_soup/$s.pt runs/r9_soup/cands4_$s.pt 0.3 6 4 0.2 4
done
echo soup5 done
