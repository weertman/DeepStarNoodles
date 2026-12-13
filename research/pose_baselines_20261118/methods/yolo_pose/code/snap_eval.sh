#!/bin/bash
# snap_eval.sh <exp> <epoch>: when runs/<exp>/results.csv has <epoch> rows, copy last.pt to ep<epoch>.pt and
# run the single-view val sweep on it (NMS iou 0.7), so an in-progress run can be compared with e001 at the same epoch.
cd /workspace/pb/methods/yolo_pose
exp=$1; ep=$2
until [ "$(($(wc -l < runs/$exp/results.csv) - 1))" -ge "$ep" ]; do sleep 30; done
sleep 60; cp runs/$exp/weights/last.pt runs/$exp/ep$ep.pt
venv/bin/python code/sweep.py --exp $exp --weights runs/$exp/ep$ep.pt --end2end 0 --iou 0.7 --dedup 0,6,8,10 --tag ep${ep}_nms0.7 > logs/sw_${exp}_ep$ep.log 2>&1
echo "EXIT $?" >> logs/sw_${exp}_ep$ep.log
