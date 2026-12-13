#!/bin/bash
# Round 6: px33 = stage-3 sibling (same crops and stage-1 context as px28) regressing tip and base proximity
# (cone 1 - d/16 around each annotated arm's last / first point). Hypothesis: half of the good-centre false
# positives are near misses whose tip (65%) or base is wrong; a tip/base map gives the trace classifier direct
# evidence of where an arm ends and starts.
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
FE="--tube-r 2 --band 3 --sigmas 1,1.5,2,3,4,6,8,12,16,24 --orient-sigmas 2,4,8,16 --iters 400 --patience 60 --procs 16 --extra 1"
export OMP_NUM_THREADS=16
date
taskset -c 0-15 ../venv/bin/python train_pixel.py --out $M/runs/px33/model.pkl --only-first 2031 --skip 700 --n-images 1331 $FE --stage1 $M/runs/px14/model.pkl --target tb --dmax 16
date
export OMP_NUM_THREADS=1
for k in tip base; do
  taskset -c 0-15 ../venv/bin/python cache_dist.py --procs 16 --model $M/runs/px33/model_$k.pkl --like $M/runs/px15/val_probs.npz --out $M/runs/px33/val_$k.npz
  taskset -c 0-15 ../venv/bin/python cache_dist.py --procs 16 --split train --model $M/runs/px33/model_$k.pkl --like $M/runs/px15/heldout_probs.npz --out $M/runs/px33/heldout_$k.npz
  date
done
echo DONE
