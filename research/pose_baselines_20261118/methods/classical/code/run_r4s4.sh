#!/bin/bash
# Round 4: stage 4 (px29) on 1000 set-B crops: filter bank + auto-context of the stage-3 g3 map + sibling context
# (px15 tube, px24 distance, px28 separation); one feature pass, three targets (class / distance / separation).
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
FE="--tube-r 2 --band 3 --sigmas 1,1.5,2,3,4,6,8,12,16,24 --orient-sigmas 2,4,8,16 --iters 400 --patience 60 --procs 16 --extra 1"
export OMP_NUM_THREADS=1
date
taskset -c 0-15 ../venv/bin/python train_pixel.py --out $M/runs/px29/model.pkl --exclude-first 2031 --n-images 1000 $FE --stage1-cfg $M/runs/px29/stage3_cfg.json --target multi --dmax 12
date
P4="--cls $M/runs/px29/model_cls.pkl --dist $M/runs/px29/model_dist.pkl --sep $M/runs/px29/model_sep.pkl"
taskset -c 0-15 ../venv/bin/python cache_multi.py --procs 16 $P4 --out $M/runs/px29/val
date
taskset -c 0-15 ../venv/bin/python cache_multi.py --procs 16 $P4 --split train --subset-first 2031 --limit 700 --out $M/runs/px29/heldout
date
CL=$M/runs/px24/trace_clf_gmean_2.pkl
taskset -c 0-15 ../venv/bin/python trace_ctx.py dump --procs 16 --probs $M/runs/px29/val_g3.npz --probs2 $M/runs/px29/val_gmean.npz --split val --clf $CL --out $M/runs/ctx/val_px29g3m24.pkl
taskset -c 0-15 ../venv/bin/python trace_ctx.py dump --procs 16 --probs $M/runs/px29/heldout_g3.npz --probs2 $M/runs/px29/heldout_gmean.npz --split train --clf $CL --out $M/runs/ctx/ho_px29g3m24.pkl
date
export OMP_NUM_THREADS=16
taskset -c 0-15 ../venv/bin/python trace_ctx.py fit1 --dumps $M/runs/ctx/ho_px29g3m24.pkl,$M/runs/ctx/ho_px11_geo.pkl --val $M/runs/ctx/val_px29g3m24.pkl --out $M/runs/px29/trace_clf_g3m24_2.pkl
taskset -c 0-15 ../venv/bin/python trace_ctx.py fit1 --dumps $M/runs/ctx/ho_px29g3m24.pkl,$M/runs/ctx/ho_px28g3m24.pkl --val $M/runs/ctx/val_px29g3m24.pkl --out $M/runs/px29/trace_clf_g3m24_34.pkl
date
echo DONE
