#!/bin/bash
# Round 6: bag5 on the dumps with disc-free tip->base candidates (tb_cands) + tip/base trace features; val grid.
M=$CAMPAIGN/methods/classical
cd $M/code
date
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 0-15 ../venv/bin/python bag.py --dumps $M/runs/ctx/ho_px29g3m24_tbc.pkl,$M/runs/ctx/ho_px28g3m24_tbc.pkl --val $M/runs/ctx/val_px29g3m24_tbc.pkl --k 5 --save $M/runs/r6/trace_clf_tbc_bag5.pkl
date
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0-15 ../venv/bin/python evalclf.py $M/runs/ctx/val_px29g3m24_tbc.pkl $M/runs/r6/trace_clf_tbc_bag5.pkl 0.3,0.35,0.4 0.2,0.25
date
echo DONE
