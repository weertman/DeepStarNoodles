#!/usr/bin/env bash
# Round 5: offline ensemble readout. bash code/ens_eval.sh <name> cands_a.pt cands_b.pt ...  (from methods/keypoint_rcnn)
set -e
N=$1; shift; O=runs/r5_ens/$N; mkdir -p $O
CUDA_VISIBLE_DEVICES= venv/bin/python code/ens.py $O/raw.pt 3 10 "$@"
venv/bin/python code/sweep.py $O/raw.pt --procs 2 --min_thr 0.4 --thr_grid 0.6,0.7,0.8,0.85,0.9 --out $O/sweep.json | head -3 > $O/sweep.txt
T=$(head -1 $O/sweep.txt | venv/bin/python -c "import json,sys;r=json.loads(sys.stdin.read());print(r['thr'],r['box_nms'],r['poly_nms'])")
venv/bin/python code/make_preds.py $O/raw.pt $O/preds_ow.json $T 0 1 0.7
(cd /workspace/pb && methods/keypoint_rcnn/venv/bin/python harness/score.py --pred methods/keypoint_rcnn/$O/preds_ow.json --split val --out methods/keypoint_rcnn/$O/metrics_ow.json > /dev/null)
echo "ens $N done: $T"; head -1 $O/sweep.txt
