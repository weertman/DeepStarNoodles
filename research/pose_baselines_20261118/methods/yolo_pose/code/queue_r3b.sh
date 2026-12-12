#!/bin/bash
# Queued after queue_r3.sh (e009 + its scoring).
# e011: e001 best.pt continued 25 epochs on datasets/k12_gi_TR (train x4: original, transposed, and one copy of each
#       rotated by a random 15-75 deg angle with tight recomputed boxes). Same number of iterations as e009 (50 epochs
#       on the x2 set), so e011 vs e009 isolates the rotated copies. Hypothesis: arm directions between the 8 dihedral
#       ones are under-sampled (Ultralytics' `degrees` loosens pose boxes, so we used only +-10 deg).
# e010: e001 best.pt fine-tuned at imgsz 896 (upsampled), batch 8, 30 epochs; scored at 896. Hypothesis: trained
#       resolution helps short and tightly packed arms (inference-only upsampling, e001-s800, was a domain shift).
cd /workspace/pb/methods/yolo_pose
until grep -q '^EXIT' logs/sw_e009_tta4.log 2>/dev/null; do sleep 60; done
until grep -q '^DONE' logs/convert_TR.log 2>/dev/null; do sleep 60; done
venv/bin/python code/train.py --exp e011 --data datasets/k12_gi_TR/data.yaml --model /workspace/pb/methods/yolo_pose/runs/e001/weights/best.pt -- \
  epochs=25 imgsz=640 batch=16 workers=6 cache=disk optimizer=AdamW lr0=0.001 warmup_epochs=0.5 close_mosaic=5 > logs/e011.log 2>&1
echo "EXIT $?" >> logs/e011.log
venv/bin/python code/sweep.py --exp e011 --end2end 0 --iou 0.7 --dedup 6,8,10 --tag final_nms0.7 > logs/sw_e011_nms0.7.log 2>&1
echo "EXIT $?" >> logs/sw_e011_nms0.7.log
venv/bin/python code/sweep_tta.py --exp e011 --tag tta4 --tta 4 --merge 4,5 --confs 0.06,0.08,0.1,0.12,0.14,0.16,0.2 --dedup 7,8,9 > logs/sw_e011_tta4.log 2>&1
echo "EXIT $?" >> logs/sw_e011_tta4.log
venv/bin/python code/train.py --exp e010 --data datasets/k12_gi_T/data.yaml --model /workspace/pb/methods/yolo_pose/runs/e001/weights/best.pt -- \
  epochs=30 imgsz=896 batch=8 workers=6 cache=disk optimizer=AdamW lr0=0.001 warmup_epochs=0.5 close_mosaic=10 > logs/e010.log 2>&1
echo "EXIT $?" >> logs/e010.log
venv/bin/python code/sweep.py --exp e010 --imgsz 896 --end2end 0 --iou 0.7 --dedup 6,8,10 --tag final_nms0.7 > logs/sw_e010_nms0.7.log 2>&1
echo "EXIT $?" >> logs/sw_e010_nms0.7.log
venv/bin/python code/sweep_tta.py --exp e010 --imgsz 896 --tag tta4 --tta 4 --merge 4,5 --confs 0.06,0.08,0.1,0.12,0.14,0.16,0.2 --dedup 7,8,9 > logs/sw_e010_tta4.log 2>&1
echo "EXIT $?" >> logs/sw_e010_tta4.log
