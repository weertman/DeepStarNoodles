#!/bin/bash
# Evaluate one DEKR snapshot with one inference setting (pose NMS off, combined scores, no heatmap snapping
# unless overridden) and the DEKR post-processing grid.
# usage: dekr_eval.sh <shuffle> <snapshot.pt> <outdir> '<extra cfg json fields, e.g. "scale": 1.25, "dekr_pool": 3>'
SH=$1; SNAP=$2; d=$3; EXTRA=${4:-}
cd /workspace/pb/methods/dlc; mkdir -p $d
[ -n "$EXTRA" ] && EXTRA=", $EXTRA"
echo "{\"proj\": \"/workspace/pb/methods/dlc/runs/projK8\", \"shuffle\": $SH, \"snapshot\": \"$SNAP\", \"predictor\": {\"apply_pose_nms\": false, \"keypoint_score_type\": \"combined\", \"use_heatmap\": false}$EXTRA}" > $d/cfg.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 venv/bin/python code/evaluate.py --cfg $d/cfg.json --out $d --grid --grid-dekr > $d/eval.log 2>&1
echo "$d $(grep group_macro $d/eval.log | cut -c1-330)"
