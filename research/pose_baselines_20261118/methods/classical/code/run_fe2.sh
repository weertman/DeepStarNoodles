#!/bin/bash
# stage-1 feature A/B #2 on 4 threads: px16 = px12 + colour-likeness ridge features (extra 2)
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
FE="--tube-r 2 --band 3 --sigmas 1,1.5,2,3,4,6,8,12,16,24 --orient-sigmas 2,4,8,16 --iters 400 --patience 60 --procs 4"
export OMP_NUM_THREADS=4
taskset -c 12-15 ../venv/bin/python train_pixel.py --out $M/runs/px16/model.pkl --only-first 2031 --skip 700 --n-images 1331 $FE --extra 2
export OMP_NUM_THREADS=1
taskset -c 12-15 ../venv/bin/python cache_probs.py --procs 4 --model $M/runs/px16/model.pkl --out $M/runs/px16/val_probs.npz
echo DONE
