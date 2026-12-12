#!/bin/bash
# Round 4, second slot. One hypothesis: the 640 input that helped Base (H7 vs H3: +0.004 @8, +0.018 @4) also helps Small.
# H10 = H8's recipe (H4 ep040 + 16-epoch continuation at 0.3x lr, 100-step warm-up, fresh EMA) at 640 input instead of 512
# (--dinsize 640; --grad_ckpt 2 for memory, same math). One change vs H8: input size. ConvNeXt + PAN are fully
# convolutional / size-agnostic, so the 512-trained weights load unchanged. S at 640 costs ~188 GFLOPs, about H3's 191, so
# it also asks: at Base-512 compute, is a wider-resolution Small better than Base?
# Launched when chain7 has evaluated H8 (so no eval runs beside two trainings).
cd $CAMPAIGN/ours_hc/fused/ssl/code
PY=$PY
R=../runs
FT="--epochs 16 --lr 1.2e-4 --lr_bb 1.8e-5 --lr_neck 6e-5 --warm 100"
export CUDA_VISIBLE_DEVICES=1
until grep -q "h8_s_lvd_ft16 evaluated\|h8_s_lvd_ft16: no ep016" $R/chain7.log; do sleep 30; done
H10=h10_s_lvd_ft16_640
bash launch.sh $H10 --trunk hyb_s --dinsize 640 --grad_ckpt 2 --init $PWD/$R/h4_s_lvd_ep40/ep040.pt $FT
sleep 300; u=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits); echo "$H10 launched; GPU1 used $u MiB $(date)"
if [ "$u" -gt 47600 ]; then kill $(cat $R/$H10/pid); echo "$H10 KILLED by memory guard ($u MiB)"; fi
while kill -0 $(cat $R/$H10/pid) 2>/dev/null; do sleep 60; done
until grep -q "chain7 done" $R/chain7.log; do sleep 30; done      # H9's eval first
[ -f $R/$H10/ep016.pt ] || { echo "$H10: no ep016.pt"; exit; }
bash evalrun.sh $PWD/$R/$H10/ep016.pt $R/$H10/ep016 > $R/$H10/evalrun.log 2>&1
taskset -c 32-47 $PY evaluate.py --ckpt $R/$H10/ep016.pt --out $R/$H10/eval_ep016.json --taus 0.25 --nms_list 0,6 > $R/$H10/eval_ep016.log 2>&1
echo "$H10 evaluated $(date)"
echo chain8 done $(date)
