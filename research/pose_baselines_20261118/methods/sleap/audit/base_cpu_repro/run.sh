#!/usr/bin/env bash
M=/workspace/pb/methods/sleap; F=$M/final; OUT=/tmp/sleap_audit
source $M/venv/bin/activate
export LD_LIBRARY_PATH=$M/syslib/root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=""
cd /workspace/pb
taskset -c 64-79 python harness/run_predictor.py --predictor $F/predictor_single.py --config $F/config_base.json --labels data/val.jsonl --out $OUT/val_base_cpu.json --device cpu --batch 8 > $OUT/run.json 2> $OUT/run.err
echo "rc $?" >> $OUT/run.json
python harness/score.py --pred $OUT/val_base_cpu.json --split val --out $OUT/metrics_cpu.json > $OUT/score.log 2>&1
python harness/score.py --pred $F/val_preds_base.json --split val --out $OUT/metrics_shipped.json >> $OUT/score.log 2>&1
echo DONE >> $OUT/run.json
