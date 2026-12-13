#!/bin/bash
# Round 4: px28 = stage-3 sibling of px15 that regresses an instance-separation score (centreline x separation from the second-nearest arm)
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
FE="--tube-r 2 --band 3 --sigmas 1,1.5,2,3,4,6,8,12,16,24 --orient-sigmas 2,4,8,16 --iters 400 --patience 60 --procs 16 --extra 1"
export OMP_NUM_THREADS=16
date
taskset -c 0-15 ../venv/bin/python train_pixel.py --out $M/runs/px28/model.pkl --only-first 2031 --skip 700 --n-images 1331 $FE --stage1 $M/runs/px14/model.pkl --target sep --dmax 12
date
export OMP_NUM_THREADS=1
taskset -c 0-15 ../venv/bin/python cache_dist.py --procs 16 --model $M/runs/px28/model.pkl --like $M/runs/px15/val_probs.npz --out $M/runs/px28/val_sep.npz
date
taskset -c 0-15 ../venv/bin/python cache_dist.py --procs 16 --split train --model $M/runs/px28/model.pkl --like $M/runs/px15/heldout_probs.npz --out $M/runs/px28/heldout_sep.npz
date
echo DONE
