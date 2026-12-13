#!/bin/bash
# stage-4 auto-context: px08 on set-B crops (complement of the seed-0 2031 subset) with px07 context;
# then val maps and set-A train maps (1100 crops, unseen by px08) for the trace classifier.
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
FE="--tube-r 2 --band 3 --sigmas 1,1.5,2,3,4,6,8,12,16,24 --orient-sigmas 2,4,8,16"
export OMP_NUM_THREADS=16
taskset -c 0-15 ../venv/bin/python train_pixel.py --out $M/runs/px08/model.pkl --n-images 2031 --iters 400 --patience 60 $FE --stage1 $M/runs/px07/model.pkl --exclude-first 2031
export OMP_NUM_THREADS=1
taskset -c 0-15 ../venv/bin/python cache_probs.py --model $M/runs/px08/model.pkl --out $M/runs/px08/val_probs.npz
taskset -c 0-15 ../venv/bin/python cache_probs.py --model $M/runs/px08/model.pkl --split train --subset-first 2031 --limit 1100 --out $M/runs/px08/train_probs.npz
echo DONE
