#!/bin/bash
# Round 4: trace classifier for a combined map MODE (px15 tube x px24 distance x px28 separation)
set -e
MO=${1:-g3}
M=$CAMPAIGN/methods/classical
cd $M/code
export OMP_NUM_THREADS=1
CL=$M/runs/px24/trace_clf_gmean_2.pkl
[ -f $M/runs/px28/val_$MO.npz ] || taskset -c 0-15 ../venv/bin/python comb.py --probs $M/runs/px15/val_probs.npz --dist $M/runs/px24/val_dist.npz --sep $M/runs/px28/val_sep.npz --mode $MO --out $M/runs/px28/val_$MO.npz
taskset -c 0-15 ../venv/bin/python comb.py --probs $M/runs/px15/heldout_probs.npz --dist $M/runs/px24/heldout_dist.npz --sep $M/runs/px28/heldout_sep.npz --mode $MO --out $M/runs/px28/heldout_$MO.npz
date
taskset -c 0-15 ../venv/bin/python trace_ctx.py dump --procs 16 --probs $M/runs/px28/val_$MO.npz --split val --clf $CL --out $M/runs/ctx/val_px28$MO.pkl
taskset -c 0-15 ../venv/bin/python trace_ctx.py dump --procs 16 --probs $M/runs/px28/heldout_$MO.npz --split train --clf $CL --out $M/runs/ctx/ho_px28$MO.pkl
date
export OMP_NUM_THREADS=16
taskset -c 0-15 ../venv/bin/python trace_ctx.py fit1 --dumps $M/runs/ctx/ho_px28$MO.pkl,$M/runs/ctx/ho_px11_geo.pkl --val $M/runs/ctx/val_px28$MO.pkl --out $M/runs/px28/trace_clf_${MO}_2.pkl
taskset -c 0-15 ../venv/bin/python trace_ctx.py fit1 --dumps $M/runs/ctx/ho_px28$MO.pkl --val $M/runs/ctx/val_px28$MO.pkl --out $M/runs/px28/trace_clf_${MO}_1.pkl
date
echo DONE
