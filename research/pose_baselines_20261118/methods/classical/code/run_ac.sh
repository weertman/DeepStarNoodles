#!/bin/bash
# two-stage auto-context: stage 1 on N1 crops (seed-0 subset), stage 2 on N2 other crops; cache val probs.
# usage: run_ac.sh <exp1> <exp2> <N1> <N2> <iters> <patience>
set -e
M=$CAMPAIGN/methods/classical
cd $M/code
FE="--tube-r 2 --band 3 --sigmas 1,1.5,2,3,4,6,8,12,16,24 --orient-sigmas 2,4,8,16"
export OMP_NUM_THREADS=16
taskset -c 0-15 ../venv/bin/python train_pixel.py --out $M/runs/$1/model.pkl --n-images $3 --iters $5 --patience $6 $FE
taskset -c 0-15 ../venv/bin/python train_pixel.py --out $M/runs/$2/model.pkl --n-images $4 --iters $5 --patience $6 $FE --stage1 $M/runs/$1/model.pkl --exclude-first $3
export OMP_NUM_THREADS=1
taskset -c 0-15 ../venv/bin/python cache_probs.py --model $M/runs/$1/model.pkl --out $M/runs/$1/val_probs.npz
taskset -c 0-15 ../venv/bin/python cache_probs.py --model $M/runs/$2/model.pkl --out $M/runs/$2/val_probs.npz
echo DONE
