#!/bin/bash
# Round 3: candidate dumps of the px22 (geo-context stage 3) maps, then the trace classifier on its held-out maps.
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
export OMP_NUM_THREADS=1
CL=$M/runs/px15/trace_clf_ho2geo.pkl
taskset -c 0-11 ../venv/bin/python trace_ctx.py dump --procs 12 --probs $M/runs/px22/val_probs.npz --split val --clf $CL --out $M/runs/ctx/val_px22_geo.pkl
taskset -c 0-11 ../venv/bin/python trace_ctx.py dump --procs 12 --probs $M/runs/px22/heldout_probs.npz --split train --clf $CL --out $M/runs/ctx/ho_px22_geo.pkl
taskset -c 0-11 ../venv/bin/python trace_ctx.py fit1 --dumps $M/runs/ctx/ho_px22_geo.pkl --val $M/runs/ctx/val_px22_geo.pkl --out $M/runs/px22/trace_clf_ho1.pkl
taskset -c 0-11 ../venv/bin/python trace_ctx.py fit1 --dumps $M/runs/ctx/ho_px22_geo.pkl,$M/runs/ctx/ho_px15_geo.pkl --val $M/runs/ctx/val_px22_geo.pkl --out $M/runs/px22/trace_clf_ho2.pkl
echo DONE
