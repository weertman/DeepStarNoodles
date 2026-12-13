#!/bin/bash
# Round 4: candidate pool from two arm-centre maps (primary px28/MO, secondary SEC = runs/<dir>/{val,heldout}_<name>.npz)
set -e
MO=${1:-g3}; SECV=$2; SECH=$3; TAG=$4
M=$CAMPAIGN/methods/classical
cd $M/code
export OMP_NUM_THREADS=1
CL=$M/runs/px24/trace_clf_gmean_2.pkl
date
taskset -c 0-15 ../venv/bin/python trace_ctx.py dump --procs 16 --probs $M/runs/px28/val_$MO.npz --probs2 $SECV --split val --clf $CL --out $M/runs/ctx/val_px28$TAG.pkl
taskset -c 0-15 ../venv/bin/python trace_ctx.py dump --procs 16 --probs $M/runs/px28/heldout_$MO.npz --probs2 $SECH --split train --clf $CL --out $M/runs/ctx/ho_px28$TAG.pkl
date
export OMP_NUM_THREADS=16
taskset -c 0-15 ../venv/bin/python trace_ctx.py fit1 --dumps $M/runs/ctx/ho_px28$TAG.pkl,$M/runs/ctx/ho_px11_geo.pkl --val $M/runs/ctx/val_px28$TAG.pkl --out $M/runs/px28/trace_clf_${TAG}_2.pkl
taskset -c 0-15 ../venv/bin/python trace_ctx.py fit1 --dumps $M/runs/ctx/ho_px28$TAG.pkl --val $M/runs/ctx/val_px28$TAG.pkl --out $M/runs/px28/trace_clf_${TAG}_1.pkl
date
echo DONE
