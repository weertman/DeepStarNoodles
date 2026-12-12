#!/bin/bash
# Round 4 (left running for round 5): as run_r4s4.sh but px30 on all 2031 set-B crops: filter bank + auto-context of the stage-3 g3 map + sibling context
# (px15 tube, px24 distance, px28 separation); one feature pass, three targets (class / distance / separation).
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
FE="--tube-r 2 --band 3 --sigmas 1,1.5,2,3,4,6,8,12,16,24 --orient-sigmas 2,4,8,16 --iters 400 --patience 60 --procs 16 --extra 1"
export OMP_NUM_THREADS=1
date
taskset -c 0-15 ../venv/bin/python train_pixel.py --out $M/runs/px30/model.pkl --exclude-first 2031 --n-images 2031 $FE --stage1-cfg $M/runs/px29/stage3_cfg.json --target multi --dmax 12
date
P4="--cls $M/runs/px30/model_cls.pkl --dist $M/runs/px30/model_dist.pkl --sep $M/runs/px30/model_sep.pkl"
taskset -c 0-15 ../venv/bin/python cache_multi.py --procs 16 $P4 --out $M/runs/px30/val
date
taskset -c 0-15 ../venv/bin/python cache_multi.py --procs 16 $P4 --split train --subset-first 2031 --limit 700 --out $M/runs/px30/heldout
date
CL=$M/runs/px24/trace_clf_gmean_2.pkl
taskset -c 0-15 ../venv/bin/python trace_ctx.py dump --procs 16 --probs $M/runs/px30/val_g3.npz --probs2 $M/runs/px30/val_gmean.npz --split val --clf $CL --out $M/runs/ctx/val_px30g3m24.pkl
taskset -c 0-15 ../venv/bin/python trace_ctx.py dump --procs 16 --probs $M/runs/px30/heldout_g3.npz --probs2 $M/runs/px30/heldout_gmean.npz --split train --clf $CL --out $M/runs/ctx/ho_px30g3m24.pkl
date
export OMP_NUM_THREADS=16
taskset -c 0-15 ../venv/bin/python bag.py --dumps $M/runs/ctx/ho_px30g3m24.pkl,$M/runs/ctx/ho_px28g3m24.pkl --val $M/runs/ctx/val_px30g3m24.pkl --k 5 --save $M/runs/px30/trace_clf_g3m24_34bag5.pkl
date
echo DONE
