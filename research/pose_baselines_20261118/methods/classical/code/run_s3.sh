#!/bin/bash
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
FE="--tube-r 2 --band 3 --sigmas 1,1.5,2,3,4,6,8,12,16,24 --orient-sigmas 2,4,8,16"
export OMP_NUM_THREADS=16
taskset -c 0-15 ../venv/bin/python train_pixel.py --out $M/runs/px07/model.pkl --n-images 2031 --iters 400 --patience 60 $FE --stage1 $M/runs/px06/model.pkl --only-first 2031
export OMP_NUM_THREADS=1
taskset -c 0-15 ../venv/bin/python cache_probs.py --model $M/runs/px07/model.pkl --out $M/runs/px07/val_probs.npz
echo DONE
