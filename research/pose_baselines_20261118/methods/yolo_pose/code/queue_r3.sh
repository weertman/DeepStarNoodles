#!/bin/bash
# Round-3 (orchestrator round 2, retry) queue on pose-a:
#  1. wait for e008 (distal-40% boxes, d60; runs under the e003 queue name, log logs/e003.log); score it single view
#  2. e009: continue the better of e001 / e008 (single-view val F1; e008 must beat e001 by > 0.005) for 50 epochs,
#     AdamW lr0 1e-3 (e007 showed this recipe adds ~+0.009 F1 to e006)
#  3. e008 x4 TTA sweep (runs alongside e009)
cd /workspace/pb/methods/yolo_pose
until grep -q '^EXIT' logs/e003.log 2>/dev/null; do sleep 30; done
venv/bin/python code/sweep.py --exp e008 --end2end 0 --iou 0.7 --dedup 6,8,10 --tag final_nms0.7 > logs/sw_e008_nms0.7.log 2>&1
echo "EXIT $?" >> logs/sw_e008_nms0.7.log
F8=$(venv/bin/python -c "import json;print(json.load(open('runs/e008/metrics_final_nms0.7.json'))['f1'])" 2>/dev/null || echo 0)
if venv/bin/python -c "import sys; sys.exit(0 if float('$F8') > 0.7806 else 1)"; then
  SRC=e008; DATA=datasets/k12_gi_T_d60/data.yaml
else
  SRC=e001; DATA=datasets/k12_gi_T/data.yaml
fi
echo "e008 F1 $F8 vs e001 0.7756 (+0.005 margin): continue $SRC" > logs/e009_choice.txt
tmux new -d -s yp_tta_e008 "venv/bin/python code/sweep_tta.py --exp e008 --tag tta4 --tta 4 --merge 4,5 --confs 0.06,0.08,0.1,0.12,0.14,0.16,0.2 --dedup 7,8,9 > logs/sw_e008_tta4.log 2>&1; echo EXIT \$? >> logs/sw_e008_tta4.log"
venv/bin/python code/train.py --exp e009 --data $DATA --model /workspace/pb/methods/yolo_pose/runs/$SRC/weights/best.pt -- \
  epochs=50 imgsz=640 batch=16 workers=6 cache=disk optimizer=AdamW lr0=0.001 warmup_epochs=0.5 close_mosaic=10 > logs/e009.log 2>&1
echo "EXIT $?" >> logs/e009.log
venv/bin/python code/sweep.py --exp e009 --end2end 0 --iou 0.7 --dedup 6,8,10 --tag final_nms0.7 > logs/sw_e009_nms0.7.log 2>&1
echo "EXIT $?" >> logs/sw_e009_nms0.7.log
venv/bin/python code/sweep_tta.py --exp e009 --tag tta4 --tta 4 --merge 4,5 --confs 0.06,0.08,0.1,0.12,0.14,0.16,0.2 --dedup 7,8,9 > logs/sw_e009_tta4.log 2>&1
echo "EXIT $?" >> logs/sw_e009_tta4.log
