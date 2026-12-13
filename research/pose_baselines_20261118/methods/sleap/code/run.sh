#!/usr/bin/env bash
# run.sh <exp_id> <config.yaml> [overrides...]  -> trains in the current shell, logs to runs/<exp_id>/train.log
M=/workspace/pb/methods/sleap; source $M/code/env.sh; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
EXP=$1; CFG=$2; shift 2
mkdir -p $M/runs/$EXP
python $M/code/train.py $CFG trainer_config.run_name=$EXP trainer_config.ckpt_dir=$M/runs "$@" > $M/runs/$EXP/train.log 2>&1
echo "EXIT $?" >> $M/runs/$EXP/train.log
