#!/bin/bash
# Round 2: when M1 has finished, train d4_all (all three distillation terms together, M1 weights) as a single student.
D=$CAMPAIGN/ours_hc/fused/distill
while kill -0 $(cat $D/runs/multi_m1.pid) 2>/dev/null; do sleep 30; done
echo "$(date) M1 done; launching d4_all"
cd $D/code && bash launch_multi.sh m2 "d4_all:kd_maps=1,kd_emb=0.5,kd_anchor=1,kd_curve=0.5,kd_score=1"
