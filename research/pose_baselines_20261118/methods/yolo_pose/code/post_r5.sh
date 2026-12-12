#!/bin/bash
# Round-5 watcher (tmux yp_post_r5). queue_r4.sh's TTA sweeps use confs 0.06-0.2, too low for sigma-0.2 models
# (best conf 0.25-0.45), so rerun them from the cached raw views with a wider grid (tag tta4w).
# The queued e010 slot is redirected to e013 by overrides/e010.json (exp e013), so queue_r4.sh's e010 sweeps fail
# harmlessly (no runs/e010); this script scores e013 instead.
cd /workspace/pb/methods/yolo_pose
W="--confs 0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6 --dedup 6,7,8,9"
until grep -q '^EXIT' logs/sw_e011_tta4.log 2>/dev/null; do sleep 60; done
venv/bin/python code/sweep_tta.py --exp e011 --tag tta4w --tta 4 --merge 4,5 --cache runs/e011/rawviews_best_640_0.7_0.01.pkl $W > logs/sw_e011_tta4w.log 2>&1
echo "EXIT $?" >> logs/sw_e011_tta4w.log
until grep -q '^EXIT' logs/e010.log 2>/dev/null; do sleep 60; done
venv/bin/python code/sweep.py --exp e013 --end2end 0 --iou 0.7 --dedup 6,8,10 --tag final_nms0.7 > logs/sw_e013_nms0.7.log 2>&1
echo "EXIT $?" >> logs/sw_e013_nms0.7.log
venv/bin/python code/sweep_tta.py --exp e013 --tag tta4w --tta 4 --merge 4,5 $W > logs/sw_e013_tta4w.log 2>&1
echo "EXIT $?" >> logs/sw_e013_tta4w.log
