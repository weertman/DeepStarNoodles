#!/bin/bash
# DEKR inference-setting sweep on one snapshot: pose NMS on/off x keypoint score type x heatmap snapping.
# usage: dekr_sweep.sh <snapshot.pt> <outdir> [scale]
SNAP=$1; OUT=$2; SC=${3:-1.0}
cd /workspace/pb/methods/dlc
for nms in true false; do for kst in combined center; do for uh in false true; do
  d=$OUT/nms${nms}_${kst}_uh${uh}; mkdir -p $d
  echo "{\"proj\": \"/workspace/pb/methods/dlc/runs/projK8\", \"shuffle\": 10, \"snapshot\": \"$SNAP\", \"scale\": $SC, \"predictor\": {\"apply_pose_nms\": $nms, \"keypoint_score_type\": \"$kst\", \"use_heatmap\": $uh}}" > $d/cfg.json
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 venv/bin/python code/evaluate.py --cfg $d/cfg.json --out $d --grid --grid-dekr > $d/eval.log 2>&1
  echo "$d $(grep group_macro $d/eval.log | cut -c1-200)"
done; done; done
