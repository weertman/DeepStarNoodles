#!/bin/bash
# Round 2: full-data 3-stage stack with extra=2 features (no hold-out): px19 (A, 2031) -> px20 (B, 2031) -> px21 (A); cache val.
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
FE="--tube-r 2 --band 3 --sigmas 1,1.5,2,3,4,6,8,12,16,24 --orient-sigmas 2,4,8,16 --iters 400 --patience 60 --procs 12 --extra 2"
export OMP_NUM_THREADS=12
date
taskset -c 0-11 ../venv/bin/python train_pixel.py --out $M/runs/px19/model.pkl --only-first 2031 --n-images 2031 $FE
date
taskset -c 0-11 ../venv/bin/python train_pixel.py --out $M/runs/px20/model.pkl --exclude-first 2031 --n-images 2031 $FE --stage1 $M/runs/px19/model.pkl
date
taskset -c 0-11 ../venv/bin/python train_pixel.py --out $M/runs/px21/model.pkl --only-first 2031 --n-images 2031 $FE --stage1 $M/runs/px20/model.pkl
date
export OMP_NUM_THREADS=1
taskset -c 0-11 ../venv/bin/python cache_probs.py --procs 12 --model $M/runs/px21/model.pkl --out $M/runs/px21/val_probs.npz
date
echo DONE
