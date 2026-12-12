#!/bin/bash
D=$CAMPAIGN/ours_hc/fused/distill
STUDENTS=d4_all bash $D/code/chain_eval.sh
for ep in 060 070 080; do bash $D/code/by8.sh $D/runs/d4_all/ep$ep; done
echo d4 evals done $(date)
