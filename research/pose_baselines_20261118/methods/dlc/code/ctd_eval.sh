#!/bin/bash
# BUCTD eval: on pose-c dump DEKR conditions + CTD poses for val (ctd_dump.py), then locally grid CTD-only and
# CTD/DEKR fusion rules (ctd_fuse.py) and score the best with harness/score.py. Run from the local base B.
# usage: ctd_eval.sh <ctd snapshot e.g. snapshot-004.pt> <exp dir under runs/> [bu shuffle] [bu snapshot] ['<extra json fields>']
SN=$1; EXP=$2; BSH=${3:-19}; BSN=${4:-snapshot-040.pt}; EXTRA=${5:-}
[ -n "$EXTRA" ] && EXTRA=", $EXTRA"
B=$(pwd)
harness/pod pose-c "cd /workspace/pb/methods/dlc; P=/workspace/pb/methods/dlc/runs/projK8; BS=\$(ls \$P/dlc-models-pytorch/iteration-0/*shuffle$BSH/train/$BSN); CS=\$(ls \$P/dlc-models-pytorch/iteration-0/*shuffle7/train/$SN); d=runs/$EXP; mkdir -p \$d; echo '{\"bu\": {\"proj\": \"'\$P'\", \"shuffle\": $BSH, \"snapshot\": \"'\$BS'\", \"predictor\": {\"apply_pose_nms\": false, \"keypoint_score_type\": \"combined\", \"use_heatmap\": false}, \"dekr_pool\": 3}, \"ctd_proj\": \"'\$P'\", \"ctd_shuffle\": 7, \"ctd_snapshot\": \"'\$CS'\", \"cond_pthr\": 0.05, \"cond_min_kpts\": 6, \"cond_arm_thr\": 0.1, \"cond_dedupe_px\": 5.0$EXTRA}' > \$d/cfg.json; OMP_NUM_THREADS=2 venv/bin/python code/ctd_dump.py --cfg \$d/cfg.json --out \$d > \$d/dump.log 2>&1; tail -2 \$d/dump.log"
L=methods/dlc/local_eval/$EXP; mkdir -p $L
harness/pod pose-c --get /workspace/pb/methods/dlc/runs/$EXP/both.pkl $L/both.pkl
harness/pod pose-c --get /workspace/pb/methods/dlc/runs/$EXP/cfg.json $L/cfg.json
PY=~/miniforge3/envs/pytorch-cu124/bin/python
PB_ROOT=$B CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 taskset -c 16-27 $PY methods/dlc/code/ctd_fuse.py $L --pool 12 > $L/fuse.log 2>&1
grep BEST $L/fuse.log
$PY harness/score.py --pred $L/preds_val.json --split val --out $L/metrics.json > /dev/null
python3 -c "import json; m=json.load(open('$L/metrics.json')); print('$EXP', {k:m[k] for k in ('precision','recall','f1','group_macro_f1','chamfer_median_px')}, {k:v['f1'] for k,v in m['by_arm_count'].items()})"
mkdir -p $L/ctdonly; $PY harness/score.py --pred $L/preds_val_ctdonly.json --split val --out $L/ctdonly/metrics.json > /dev/null
python3 -c "import json; m=json.load(open('$L/ctdonly/metrics.json')); print('$EXP CTD only', {k:m[k] for k in ('precision','recall','f1','group_macro_f1','chamfer_median_px')}, {k:v['f1'] for k,v in m['by_arm_count'].items()})"
