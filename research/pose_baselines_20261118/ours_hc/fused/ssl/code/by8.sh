#!/bin/bash
# Harness at the F1@8-chosen operating point of an evalrun: bash by8.sh <outprefix>  (e.g. ../runs/h6_t_lvd_640/ep040)
set -e; OP=$1
B=$CAMPAIGN
PY=$PY
cd $CAMPAIGN/ours_hc/fused/ssl/code
$PY - "$OP" <<'PYEOF'
import json, sys
op = sys.argv[1]; c = json.load(open(op + "_config.json")); b8 = json.load(open(op + "_choice.json"))["best_f1_8"]
c["tau"] = b8["tau"]; c["nms"] = b8["nms"]; json.dump(c, open(op + "_by8_config.json", "w"), indent=1)
PYEOF
CUDA_VISIBLE_DEVICES=1 taskset -c 32-47 $PY $B/harness/run_predictor.py --predictor $PWD/predictor.py --config ${OP}_by8_config.json \
  --labels $B/data/val.jsonl --out ${OP}_by8_preds.json > ${OP}_by8_harness.log 2>&1
$PY $B/harness/score.py --pred ${OP}_by8_preds.json --out ${OP}_by8_score.json > /dev/null
$PY tols.py ${OP}_by8_preds.json ${OP}_by8_tols.json
echo by8 done
