#!/bin/bash
# Round 4: c28 maps on 700 set-B train crops (seen by stage 2 only) -> extra trace-classifier training dumps
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
export OMP_NUM_THREADS=1
CL=$M/runs/px24/trace_clf_gmean_2.pkl
date
taskset -c 0-15 ../venv/bin/python cache_multi.py --procs 16 --split train --subset-rest 2031 --limit 700 --out $M/runs/px28/setB
date
taskset -c 0-15 ../venv/bin/python trace_ctx.py dump --procs 16 --probs $M/runs/px28/setB_g3.npz --probs2 $M/runs/px28/setB_gmean.npz --split train --clf $CL --out $M/runs/ctx/setB_px28g3m24.pkl
date
export OMP_NUM_THREADS=16
taskset -c 0-15 ../venv/bin/python trace_ctx.py fit1 --dumps $M/runs/ctx/ho_px28g3m24.pkl,$M/runs/ctx/ho_px11_geo.pkl,$M/runs/ctx/setB_px28g3m24.pkl --val $M/runs/ctx/val_px28g3m24.pkl --out $M/runs/px28/trace_clf_g3m24_B.pkl
taskset -c 0-15 ../venv/bin/python trace_ctx.py fit1 --dumps $M/runs/ctx/ho_px28g3m24.pkl,$M/runs/ctx/setB_px28g3m24.pkl --val $M/runs/ctx/val_px28g3m24.pkl --out $M/runs/px28/trace_clf_g3m24_B1.pkl
date
echo DONE
