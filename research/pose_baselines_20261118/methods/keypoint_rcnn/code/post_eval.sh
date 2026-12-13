#!/usr/bin/env bash
# Val post-processing pipeline for a finished run (run from /workspace/pb/methods/keypoint_rcnn):
#   bash code/post_eval.sh runs/<exp> [ckpt=last.pt]
# 4-view candidate dump -> Viterbi beta 3 single view and 4-view TTA (fuse 10) -> sweeps -> score.py of the best TTA setting.
set -e
R=$1; CK=${2:-last.pt}; MF=${MF:-0.12}
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True venv/bin/python code/dump_cands.py $R/$CK $R/cands4.pt 0.3 6 4 $MF 4
CUDA_VISIBLE_DEVICES= venv/bin/python code/redecode.py $R/cands4.pt $R/raw_v3.pt 3 1
venv/bin/python code/sweep.py $R/raw_v3.pt --procs 2 --min_thr 0.4 --thr_grid 0.5,0.6,0.7,0.8,0.85,0.9,0.95 --out $R/sweep_v3.json | head -3 > $R/sweep_v3.txt
CUDA_VISIBLE_DEVICES= venv/bin/python code/redecode.py $R/cands4.pt $R/raw_t4v3.pt 3 4 10
venv/bin/python code/sweep.py $R/raw_t4v3.pt --procs 2 --min_thr 0.4 --thr_grid 0.5,0.6,0.7,0.8,0.85,0.9,0.95 --out $R/sweep_t4v3.json | head -3 > $R/sweep_t4v3.txt
T=$(head -1 $R/sweep_t4v3.txt | venv/bin/python -c "import json,sys;r=json.loads(sys.stdin.read());print(r['thr'],r['box_nms'],r['poly_nms'])")
mkdir -p $R/final; venv/bin/python code/make_preds.py $R/raw_t4v3.pt $R/final/preds_t4v3.json $T
(cd /workspace/pb && methods/keypoint_rcnn/venv/bin/python harness/score.py --pred methods/keypoint_rcnn/$R/final/preds_t4v3.json --split val --out methods/keypoint_rcnn/$R/final/metrics_t4v3.json > /dev/null)
# round 3: + central-star filter (common.center_filter: outward, base_rel 0.7)
venv/bin/python code/make_preds.py $R/raw_t4v3.pt $R/final/preds_t4v3_ow.json $T 0 1 0.7
(cd /workspace/pb && methods/keypoint_rcnn/venv/bin/python harness/score.py --pred methods/keypoint_rcnn/$R/final/preds_t4v3_ow.json --split val --out methods/keypoint_rcnn/$R/final/metrics_t4v3_ow.json > /dev/null)
echo "post_eval done: setting $T"; head -1 $R/sweep_v3.txt; head -1 $R/sweep_t4v3.txt
# round 8: TTA fusion distance 6 + polyline voting (v 9, floor 0.6); small sweep of thr x poly NMS, then score.py of the best
CUDA_VISIBLE_DEVICES= venv/bin/python code/redecode.py $R/cands4.pt $R/raw_t4v3f6.pt 3 4 6
venv/bin/python code/vote_sweep.py $R/raw_t4v3f6.pt --procs 2 --grid "0.75,mean,8,0;0.8,mean,7,0;0.8,mean,8,0;0.8,mean,9,0;0.85,mean,8,0" --v 9 --floor 0.6 \
  | venv/bin/python -c "import sys,json;L=[json.loads(l) for l in sys.stdin];L.sort(key=lambda x:-x['f1']);print('\n'.join(json.dumps(x) for x in L))" > $R/sweep_t4f6v.txt
T=$(head -1 $R/sweep_t4f6v.txt | venv/bin/python -c "import json,sys;r=json.loads(sys.stdin.read());print(r['thr'],1.0,r['p1'])")
venv/bin/python code/make_preds.py $R/raw_t4v3f6.pt $R/final/preds_t4f6v.json $T 0 0 0 9 0.6 1
(cd /workspace/pb && methods/keypoint_rcnn/venv/bin/python harness/score.py --pred methods/keypoint_rcnn/$R/final/preds_t4f6v.json --split val --out methods/keypoint_rcnn/$R/final/metrics_t4f6v.json > /dev/null)
echo "post_eval f6+vote done: setting $T"; head -1 $R/sweep_t4f6v.txt
