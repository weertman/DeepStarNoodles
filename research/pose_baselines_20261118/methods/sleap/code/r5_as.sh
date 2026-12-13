#!/usr/bin/env bash
# round 5: test-time anchor search (CI run from rings of anchors around each centroid peak) + CI-based instance score
M=/workspace/pb/methods/sleap; cd $M; source code/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
G='{"score_mode":["centroid","ci","prod"],"as_select":["best","all"],"min_score":[0.05,0.1,0.15,0.2,0.25,0.3,0.4],"dedup_px":[6,8],"min_nodes":[3]}'
for t in "$@"; do python code/sweep.py --base code/evalcfg/$t.json --grid "$G" --out sweeps/$t.jsonl > /dev/null 2> sweeps/$t.err; echo "$t done $(date +%H:%M)" >> sweeps/r5_as.log; done
