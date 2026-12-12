#!/bin/bash
# e012: e001 best.pt continued 50 epochs like e009 but with OKS sigmas 0.2 (datasets/k12_gi_T_s20/data.yaml) and pose gain 24.
# batch 8 (not 16) so that it fits next to e009 under the 11 GB limit; nbs=64 gradient accumulation keeps the effective batch.
cd /workspace/pb/methods/yolo_pose
venv/bin/python code/train.py --exp e012 --data datasets/k12_gi_T_s20/data.yaml --model /workspace/pb/methods/yolo_pose/runs/e001/weights/best.pt -- \
  epochs=50 imgsz=640 batch=8 workers=4 cache=disk optimizer=AdamW lr0=0.001 warmup_epochs=0.5 close_mosaic=10 pose=24 > logs/e012.log 2>&1
echo "EXIT $?" >> logs/e012.log
venv/bin/python code/sweep.py --exp e012 --end2end 0 --iou 0.7 --dedup 6,8,10 --tag final_nms0.7 > logs/sw_e012_nms0.7.log 2>&1
echo "EXIT $?" >> logs/sw_e012_nms0.7.log
venv/bin/python code/sweep_tta.py --exp e012 --tag tta4 --tta 4 --merge 4,5 --confs 0.06,0.08,0.1,0.12,0.14,0.16,0.2 --dedup 7,8,9 > logs/sw_e012_tta4.log 2>&1
echo "EXIT $?" >> logs/sw_e012_tta4.log
