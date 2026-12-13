#!/usr/bin/env bash
# eval.sh <out_dir> <predictor_config.json> [labels=val]  -> out_dir/{preds.json,metrics.json,run.json}
M=/workspace/pb/methods/sleap; source $M/code/env.sh; export OMP_NUM_THREADS=4
OUT=$(realpath -m $1); CFG=$(realpath $2); mkdir -p $OUT; cp $CFG $OUT/config.json
cd /workspace/pb
python harness/run_predictor.py --predictor $M/code/predictor.py --config $CFG --labels data/val.jsonl --out $OUT/preds.json --batch 8 > $OUT/run.json 2> $OUT/run.err || { tail -5 $OUT/run.err; exit 1; }
# system python3 on this pod lacks scipy (needed by the scorer); the venv python runs the same score.py
python harness/score.py --pred $OUT/preds.json --split val --out $OUT/metrics.json > /dev/null
python -c "import json;m=json.load(open('$OUT/metrics.json'));r=json.loads(open('$OUT/run.json').read().strip().splitlines()[-1]);print('$OUT', 'P',m['precision'],'R',m['recall'],'F1',m['f1'],'gF1',m['group_macro_f1'],'cham',m['chamfer_median_px'],'by',{k:v['f1'] for k,v in m['by_arm_count'].items()},'pred_s',r['predict_s'])"
