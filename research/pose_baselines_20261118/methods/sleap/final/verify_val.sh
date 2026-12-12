#!/usr/bin/env bash
# verify_val.sh [out_dir]: frozen predictor on data/val.jsonl through the harness, then the harness scorer.
# (system python3 on pose-b lacks scipy, so score.py runs under the venv python: same script, same data)
M=/workspace/pb/methods/sleap; F=$M/final; OUT=${1:-$F/val_check}
source $M/venv/bin/activate
export LD_LIBRARY_PATH=$M/syslib/root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
mkdir -p $OUT; cd /workspace/pb
python harness/run_predictor.py --predictor $F/predictor.py --config $F/config.json --labels data/val.jsonl \
  --out $OUT/preds.json --batch 8 > $OUT/run.json 2> $OUT/run.err || { tail -5 $OUT/run.err; exit 1; }
python harness/score.py --pred $OUT/preds.json --split val --out $OUT/metrics.json > /dev/null
python -c "import json;m=json.load(open('$OUT/metrics.json'));print(json.dumps({k:m[k] for k in ('precision','recall','f1','group_macro_f1','chamfer_median_px')}))"
cat $OUT/run.json
