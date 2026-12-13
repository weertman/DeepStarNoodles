#!/bin/bash
# Rerun the tip track's best (ftF_focal_e3: fine-tuned Hydra epoch_003 + published tracer + chain refit on train1000)
# with a copy of tiphead/code in checker/tipchain/code (outputs under checker/tipchain/). GPU1, CPUs 12-23.
C=$CAMPAIGN/ours_hc/checker
until grep -q DONE $C/logs/reruns.log; do sleep 20; done
cd $C/tipchain/code
CUDA_VISIBLE_DEVICES=1 taskset -c 12-23 $PY eval_seeds.py \
  --tracer $DSN_REPO/MODELS/tracer.pt --name ftF_focal_e3_recheck --threads 6 \
  --hydra $CAMPAIGN/ours_hc/tiphead/hydra_runs/ftF_focal/full10ch_20261125_143625/epoch_003.pt
echo TIPDONE
