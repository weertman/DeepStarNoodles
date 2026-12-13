#!/usr/bin/env bash
# collect.sh <exp> [weights-file (default best.pt)] [imgsz]  -- standard post sweep on val for a trained run (run on the pod)
set -e
cd /workspace/pb/methods/armseg
E=$1; W=${2:-best.pt}; IMG=${3:-768}
OMP_NUM_THREADS=1 venv/bin/python code/sweep.py --exp $E --tag ${W%.pt} --weights runs/$E/weights/$W --imgsz $IMG --procs 4 \
  --base '{"extend":0,"far_ratio":3}' --grid '{"conf":[0.15,0.2,0.25,0.3,0.35],"mask_nms":[0.2,0.3,0.4]}' 2>&1 | grep -vE "WARN"
