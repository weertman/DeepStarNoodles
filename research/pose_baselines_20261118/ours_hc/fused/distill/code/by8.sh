#!/bin/bash
# Harness at the evalvar F1@8-chosen operating point (as stage 2 reported A): <outprefix> from evalrun.sh -> <outprefix>_by8_*
set -e
OP=$1
B=$CAMPAIGN
D=$B/ours_hc/fused/distill
PY=$PY
export CUDA_VISIBLE_DEVICES=${GPU:-1}
cd $D/code
$PY - "$OP" <<'PYEOF'
import json, sys
op = sys.argv[1]
c = json.load(open(op + "_config.json")); b8 = json.load(open(op + "_choice.json"))["best_f1_8"]
c.update(tau=b8["tau"], nms=b8["nms"]); json.dump(c, open(op + "_by8_config.json", "w"), indent=1)
PYEOF
taskset -c ${CPUS:-24-35} $PY $B/harness/run_predictor.py --predictor $D/code/predictor.py --config ${OP}_by8_config.json \
  --labels $B/data/val.jsonl --out ${OP}_by8_preds.json > ${OP}_by8_harness.log 2>&1
$PY $B/harness/score.py --pred ${OP}_by8_preds.json --out ${OP}_by8_score.json > /dev/null
$PY tols.py ${OP}_by8_preds.json ${OP}_by8_tols.json
