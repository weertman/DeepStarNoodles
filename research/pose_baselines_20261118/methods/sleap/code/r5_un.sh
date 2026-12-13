#!/usr/bin/env bash
# round 5: centroid union / ConvNeXt-Small centroid sweeps (smaller grid: score mode x min_score x dedup)
M=/workspace/pb/methods/sleap; cd $M; source code/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
G='{"score_mode":["centroid","prod"],"min_score":[0.02,0.035,0.05,0.1,0.15,0.2,0.25,0.3],"dedup_px":[6,8],"min_nodes":[3]}'
for t in "$@"; do python code/sweep.py --base code/evalcfg/$t.json --grid "$G" --out sweeps/$t.jsonl > /dev/null 2> sweeps/$t.err; echo "$t done $(date +%H:%M)" >> sweeps/r5_un.log; done
