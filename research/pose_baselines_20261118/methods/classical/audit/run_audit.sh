#!/bin/bash
cd $CAMPAIGN
F=methods/classical/final; A=methods/classical/audit; PY=methods/classical/venv/bin/python
SC=$HOME/miniforge3/envs/pytorch-cu124/bin/python
export OMP_NUM_THREADS=1
for c in config config_single; do
  taskset -c 24-39 $PY harness/run_predictor.py --predictor $F/predictor.py --config $F/$c.json --labels data/val.jsonl --out $A/val_$c.json --device cpu --batch 16
  CUDA_VISIBLE_DEVICES="" $SC harness/score.py --pred $A/val_$c.json --split val --out $A/metrics_$c.json
done
echo ALLDONE
