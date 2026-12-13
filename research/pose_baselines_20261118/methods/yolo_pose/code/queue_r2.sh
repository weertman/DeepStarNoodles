#!/bin/bash
# Round-2 queue on pose-a (replaces next_after_e002.sh):
#  1. wait for e002 (yolo26m, 30 ep); score it single-view (sweep.py)
#  2. e006: e001 recipe but boxes around the distal 60 % of each arm (datasets/k12_gi_T_d40), 40 epochs
#  3. e004: continue the better of e001/e002 (single-view val F1) for 40-50 epochs at lr0 1e-3
cd /workspace/pb/methods/yolo_pose
while tmux has-session -t yp_q_e002 2>/dev/null; do sleep 60; done
venv/bin/python code/sweep.py --exp e002 --end2end 0 --iou 0.7 --dedup 0,6,8,10 --tag final_nms0.7 > logs/sw_e002_nms0.7.log 2>&1
echo "EXIT $?" >> logs/sw_e002_nms0.7.log
venv/bin/python code/train.py --exp e006 --data datasets/k12_gi_T_d40/data.yaml --model yolo26s-pose.pt -- \
  epochs=40 imgsz=640 batch=16 workers=6 cache=disk > logs/e006.log 2>&1
echo "EXIT $?" >> logs/e006.log
F2=$(venv/bin/python -c "import json;print(json.load(open('runs/e002/metrics_final_nms0.7.json'))['f1'])" 2>/dev/null || echo 0)
if venv/bin/python -c "import sys; sys.exit(0 if float('$F2') > 0.7756 else 1)"; then
  echo "e002 F1 $F2 > e001 0.7756: continue e002 (m) for 40 epochs" > logs/e004_choice.txt
  venv/bin/python code/train.py --exp e004 --data datasets/k12_gi_T/data.yaml --model /workspace/pb/methods/yolo_pose/runs/e002/weights/best.pt -- \
    epochs=40 imgsz=640 batch=8 workers=6 cache=disk optimizer=AdamW lr0=0.001 warmup_epochs=0.5 close_mosaic=10 > logs/e004.log 2>&1
else
  echo "e002 F1 $F2 <= e001 0.7756: continue e001 (s) for 50 epochs" > logs/e004_choice.txt
  venv/bin/python code/train.py --exp e004 --data datasets/k12_gi_T/data.yaml --model /workspace/pb/methods/yolo_pose/runs/e001/weights/best.pt -- \
    epochs=50 imgsz=640 batch=16 workers=6 cache=disk optimizer=AdamW lr0=0.001 warmup_epochs=0.5 close_mosaic=10 > logs/e004.log 2>&1
fi
echo "EXIT $?" >> logs/e004.log
