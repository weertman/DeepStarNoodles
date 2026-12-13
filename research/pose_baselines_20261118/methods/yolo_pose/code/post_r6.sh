#!/bin/bash
# Round-6 watcher (tmux yp_post_r6): inference with a 64-px grey border (pad 64, found in round 6 of the campaign)
# for e011 and e013 once their own sweeps are done, and 2-model fusions with e012 (pad 64; 4 flips and 8 views each).
cd /workspace/pb/methods/yolo_pose
W="--confs 0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6 --dedup 6,7,8"
F="--confs 0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5 --dedup 6,7,8"
P12=runs/e012/rawviews8_best_pad64.pkl  # 8 dihedral views at pad 64
until grep -q '^EXIT' logs/e011.log 2>/dev/null; do sleep 30; done
venv/bin/python code/sweep_tta.py --exp e011 --pad 64 --tta 1,4,8 --merge 5,6 --tag pad64_tta8 $W 2>&1 | grep -v WARN > logs/sw_e011_pad64.log
echo "EXIT $?" >> logs/sw_e011_pad64.log
venv/bin/python code/fuse_multi.py --pkls $P12,runs/e011/rawviews_best_640_0.7_0.01_pad64.pkl --tta 4,8 --merge 5,6 $F > logs/fuse_e012_e011_pad64.log 2>&1
echo "EXIT $?" >> logs/fuse_e012_e011_pad64.log
until grep -q '^EXIT' logs/sw_e013_tta4w.log 2>/dev/null; do sleep 60; done
venv/bin/python code/sweep_tta.py --exp e013 --pad 64 --tta 1,4,8 --merge 5,6 --tag pad64_tta8 $W 2>&1 | grep -v WARN > logs/sw_e013_pad64.log
echo "EXIT $?" >> logs/sw_e013_pad64.log
venv/bin/python code/fuse_multi.py --pkls $P12,runs/e013/rawviews_best_640_0.7_0.01_pad64.pkl --tta 4,8 --merge 5,6 $F > logs/fuse_e012_e013_pad64.log 2>&1
echo "EXIT $?" >> logs/fuse_e012_e013_pad64.log
