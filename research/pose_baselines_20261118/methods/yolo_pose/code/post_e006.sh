#!/bin/bash
# Round 3: score e006 when its training ends (single view sweep, then x4 flip TTA sweep).
cd /workspace/pb/methods/yolo_pose
until grep -q '^EXIT' logs/e006.log 2>/dev/null; do sleep 30; done
venv/bin/python code/sweep.py --exp e006 --end2end 0 --iou 0.7 --dedup 0,6,8,10 --tag final_nms0.7 > logs/sw_e006_nms0.7.log 2>&1
echo "EXIT $?" >> logs/sw_e006_nms0.7.log
venv/bin/python code/sweep_tta.py --exp e006 --tag tta4 --tta 4 --merge 4,5 --confs 0.06,0.08,0.1,0.12,0.14,0.16,0.2 --dedup 7,8,9 > logs/sw_e006_tta4.log 2>&1
echo "EXIT $?" >> logs/sw_e006_tta4.log
