#!/bin/bash
# Last round (orchestrator round 6, tmux yp_q_r7). e013 (yolo26m, 30 epochs) ran at ~8.8 min/epoch and could not finish
# inside the round (~4.4 h), so it was stopped after epoch 2 and continued as e014: e013 last.pt (epoch 2) trained
# 12 more epochs on the same recipe (sigma 0.2, pose 24, AdamW 1e-3, warmup 0.5, batch 8), close_mosaic 4.
# Then pad-64 sweeps (single / x4 / x8) and the fusion with e011 pad 64.
cd /workspace/pb/methods/yolo_pose
cp runs/e013/weights/last.pt runs/e013_ep2_last.pt
venv/bin/python code/train.py --exp e014 --data datasets/k12_gi_T_s20/data.yaml --model /workspace/pb/methods/yolo_pose/runs/e013_ep2_last.pt -- \
  epochs=12 imgsz=640 batch=8 workers=6 cache=disk optimizer=AdamW lr0=0.001 warmup_epochs=0.5 close_mosaic=4 pose=24 > logs/e014.log 2>&1
echo "EXIT $?" >> logs/e014.log
W="--confs 0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6 --dedup 6,7,8"
F="--confs 0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5 --dedup 6,7,8"
venv/bin/python code/sweep_tta.py --exp e014 --pad 64 --tta 1,4,8 --merge 5,6 --tag pad64_tta8 $W 2>&1 | grep -v WARN > logs/sw_e014_pad64.log
echo "EXIT $?" >> logs/sw_e014_pad64.log
venv/bin/python code/fuse_multi.py --pkls runs/e011/rawviews_best_640_0.7_0.01_pad64.pkl,runs/e014/rawviews_best_640_0.7_0.01_pad64.pkl --tta 4,8 --merge 5,6 $F > logs/fuse_e011_e014_pad64.log 2>&1
echo "EXIT $?" >> logs/fuse_e011_e014_pad64.log
