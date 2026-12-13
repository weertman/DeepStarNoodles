#!/bin/bash
# Final readout, base version (2026-11-19): val + test predictions of config_base.json. Local CPU, cores 24-39, no GPU.
cd $CAMPAIGN
F=methods/classical/final; PY=methods/classical/venv/bin/python
SC=$HOME/miniforge3/envs/pytorch-cu124/bin/python
export OMP_NUM_THREADS=1
run() { taskset -c 24-39 $PY harness/run_predictor.py --predictor $F/predictor.py --config $F/config_base.json --labels $1 --out $2 --device cpu --batch 16; }
run data/val.jsonl $F/val_preds_base.json && \
  CUDA_VISIBLE_DEVICES="" $SC harness/score.py --pred $F/val_preds_base.json --split val --out $F/val_metrics_base.json
run test_public/crops.jsonl $F/test_preds_base.json
echo ALLDONE
