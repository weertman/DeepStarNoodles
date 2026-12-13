#!/usr/bin/env bash
# Round 7: D4 TTA readout of a run with cands8.pt (8 views: flips x transpose).  bash code/d4_eval.sh runs/<exp>
# Viterbi beta 3, fuse 10 over the 8 views -> sweep -> make_preds (best setting, with and without the central-star filter) -> score.py.
set -e
R=$1
CUDA_VISIBLE_DEVICES= venv/bin/python code/redecode.py $R/cands8.pt $R/raw_t8v3.pt 3 8 10
venv/bin/python code/sweep.py $R/raw_t8v3.pt --procs 2 --min_thr 0.4 --thr_grid 0.6,0.7,0.75,0.8,0.85,0.9 --out $R/sweep_t8v3.json | head -3 > $R/sweep_t8v3.txt
T=$(head -1 $R/sweep_t8v3.txt | venv/bin/python -c "import json,sys;r=json.loads(sys.stdin.read());print(r['thr'],r['box_nms'],r['poly_nms'])")
mkdir -p $R/final
venv/bin/python code/make_preds.py $R/raw_t8v3.pt $R/final/preds_t8v3.json $T
venv/bin/python code/make_preds.py $R/raw_t8v3.pt $R/final/preds_t8v3_ow.json $T 0 1 0.7
for x in t8v3 t8v3_ow; do
  (cd /workspace/pb && methods/keypoint_rcnn/venv/bin/python harness/score.py --pred methods/keypoint_rcnn/$R/final/preds_$x.json --split val --out methods/keypoint_rcnn/$R/final/metrics_$x.json > /dev/null)
done
echo "d4 done: $T"; head -1 $R/sweep_t8v3.txt
grep -h '"f1"\|"precision"\|"recall"\|group_macro' $R/final/metrics_t8v3.json $R/final/metrics_t8v3_ow.json | tr -d '\n '; echo
