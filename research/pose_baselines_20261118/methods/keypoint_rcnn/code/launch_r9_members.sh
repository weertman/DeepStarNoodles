#!/usr/bin/env bash
# Round 9: two more short fine-tunes of e10's epoch-32 weights as extra soup members (5 epochs, peak lr 0.002, warmup
# 300, other seeds; e17 with zoom-out), trained in parallel (GPU otherwise idle), no in-training eval; then
# soup(e10, e12, e13, e16, e17) and soup(e10, e12, e13, e16) + 4-view candidate dumps for the local readout.
cd /workspace/pb/methods/keypoint_rcnn; R=runs; P=venv/bin/python; E10=$R/e10_K12_s512_bs4_ep32_photo2_kpx10_x101
C="--backbone resnext101_32x8d --resume $E10/ep32.pt --K 12 --epochs 5 --bs 4 --lr 0.002 --warmup 300 --box_batch 256 --photo 2 --kp_expand 0,0.1 --mem_frac 0.22 --eval_bs 2 --workers 3 --eval_every 99"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $P code/train.py --exp e16_ft_e10_ep5_lr002_s1 --seed 1 $C > runs/e16.out 2>&1 &
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $P code/train.py --exp e17_ft_e10_ep5_lr002_zoom15_s2 --seed 2 --zoom_p 0.15 --zoom_lo 0.4 $C > runs/e17.out 2>&1 &
wait
$P code/soup.py runs/r9_soup/s5m.pt $E10/last.pt $R/e12_ft_e10_ep16_lr002/last.pt $R/e13_ft_e10_ep16_lr002_zoom15/last.pt $R/e16_ft_e10_ep5_lr002_s1/last.pt $R/e17_ft_e10_ep5_lr002_zoom15_s2/last.pt
for s in s5m; do
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $P code/dump_cands.py runs/r9_soup/$s.pt runs/r9_soup/cands4_$s.pt 0.3 6 4 0.2 4
done
echo members done
