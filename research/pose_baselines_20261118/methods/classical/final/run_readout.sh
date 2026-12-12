#!/bin/bash
# Final readout (2026-11-19): val single-pass, test best, test single-pass. Local CPU, cores 24-39.
cd $CAMPAIGN
F=methods/classical/final; PY=methods/classical/venv/bin/python
export OMP_NUM_THREADS=1
run() { taskset -c 24-39 $PY harness/run_predictor.py --predictor $F/predictor.py --config $F/$1 --labels $2 --out $3 --device cpu --batch 16; }
run config_single.json data/val.jsonl $F/val_preds_single.json && \
  CUDA_VISIBLE_DEVICES="" $HOME/miniforge3/envs/pytorch-cu124/bin/python harness/score.py --pred $F/val_preds_single.json --split val --out $F/val_metrics_single.json
run config.json test_public/crops.jsonl $F/test_preds.json
run config_single.json test_public/crops.jsonl $F/test_preds_single.json
echo ALLDONE
