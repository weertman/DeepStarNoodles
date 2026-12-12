#!/bin/bash
# Evaluate one checkpoint on val: evalvar sweep (paper matcher, NMS 5/6 x tau 0.19-0.35), choose the operating point by
# F1@8 and by F1@8 + F1@4, then run the harness (run_predictor -> score.py, tols at 2-8 px) at the sum-chosen point.
#   bash evalrun.sh <ckpt> <outprefix>
set -e
CK=$1; OP=$2
S2=$CAMPAIGN/ours_hc/fused/distill
B=$CAMPAIGN
PY=$PY
export CUDA_VISIBLE_DEVICES=${GPU:-1}
cd $S2/code
taskset -c ${CPUS:-24-35} $PY evalvar.py --ckpt $CK --out ${OP}_evalvar.json --nms 5,6 \
  --taus 0.19,0.21,0.23,0.24,0.25,0.26,0.27,0.28,0.29,0.31,0.33,0.35 > ${OP}_evalvar.log 2>&1
$PY - "$CK" "$OP" <<'EOF'
import json, sys
ck, op = sys.argv[1:3]
d = json.load(open(op + "_evalvar.json"))
b8 = max(d, key=lambda r: (r["f1_8"], r["f1_4"])); bs = max(d, key=lambda r: r["f1_8"] + r["f1_4"])
cfg = {"ckpt": ck, "tau": bs["tau"], "nms": bs["nms"], "npts": 100, "amp": "bf16", "channels_last": True, "ktip": 16, "cuda_graph": True, "graph_max_batch": 4}
json.dump(cfg, open(op + "_config.json", "w"), indent=1)
json.dump({"best_f1_8": b8, "best_sum": bs}, open(op + "_choice.json", "w"), indent=1)
print("evalvar best @8", b8["nms"], b8["tau"], b8["f1_8"], b8["f1_4"], "| best sum", bs["nms"], bs["tau"], bs["f1_8"], bs["f1_4"])
EOF
taskset -c ${CPUS:-24-35} $PY $B/harness/run_predictor.py --predictor $S2/code/predictor.py --config ${OP}_config.json \
  --labels $B/data/val.jsonl --out ${OP}_preds.json > ${OP}_harness.log 2>&1
$PY $B/harness/score.py --pred ${OP}_preds.json --out ${OP}_score.json > /dev/null
$PY tols.py ${OP}_preds.json ${OP}_tols.json
