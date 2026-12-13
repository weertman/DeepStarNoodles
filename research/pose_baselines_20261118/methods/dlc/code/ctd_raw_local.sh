#!/bin/bash
# BUCTD eval: DEKR (conditions) -> CTD on pose-c (raw.pkl of CTD poses), then the CTD post-processing grid locally.
# usage (from the local base B): ctd_raw_local.sh <ctd snapshot e.g. snapshot-004.pt> <exp dir under runs/> [bu shuffle] [bu snapshot] ['<extra json fields>']
SN=$1; EXP=$2; BSH=${3:-19}; BSN=${4:-snapshot-040.pt}; EXTRA=${5:-}
[ -n "$EXTRA" ] && EXTRA=", $EXTRA"
B=$(pwd)
harness/pod pose-c "cd /workspace/pb/methods/dlc; P=/workspace/pb/methods/dlc/runs/projK8; BS=\$(ls \$P/dlc-models-pytorch/iteration-0/*shuffle$BSH/train/$BSN); CS=\$(ls \$P/dlc-models-pytorch/iteration-0/*shuffle7/train/$SN); d=runs/$EXP; mkdir -p \$d; echo '{\"module\": \"ctd_predictor\", \"bu\": {\"proj\": \"'\$P'\", \"shuffle\": $BSH, \"snapshot\": \"'\$BS'\", \"predictor\": {\"apply_pose_nms\": false, \"keypoint_score_type\": \"combined\", \"use_heatmap\": false}, \"dekr_pool\": 3}, \"ctd_proj\": \"'\$P'\", \"ctd_shuffle\": 7, \"ctd_snapshot\": \"'\$CS'\", \"cond_pthr\": 0.05, \"cond_min_kpts\": 6, \"cond_arm_thr\": 0.1, \"cond_dedupe_px\": 5.0$EXTRA}' > \$d/cfg.json; OMP_NUM_THREADS=2 venv/bin/python code/evaluate.py --cfg \$d/cfg.json --out \$d > \$d/infer.log 2>&1; grep -c precision \$d/infer.log; grep 'inference s' \$d/infer.log" | tail -2
L=methods/dlc/local_eval/$EXP; mkdir -p $L
harness/pod pose-c --get /workspace/pb/methods/dlc/runs/$EXP/raw.pkl $L/raw.pkl
harness/pod pose-c --get /workspace/pb/methods/dlc/runs/$EXP/cfg.json $L/cfg.json
PB_ROOT=$B CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 taskset -c 16-27 ~/miniforge3/envs/pytorch-cu124/bin/python methods/dlc/code/evaluate.py --cfg $L/cfg.json --out $L --grid --raw $L/raw.pkl --pool 12 > $L/eval.log 2>&1
echo "$EXP $(grep group_macro $L/eval.log | cut -c1-300)"
