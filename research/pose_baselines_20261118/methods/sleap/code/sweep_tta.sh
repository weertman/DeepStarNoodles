#!/usr/bin/env bash
M=/workspace/pb/methods/sleap; cd $M; source code/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
G='{"min_score":[0.2,0.25,0.3,0.35],"dedup_px":[8],"min_nodes":[3,4]}'
for t in tta21 tta41 tta81 tta44 s06 s07; do python code/sweep.py --base code/evalcfg/td_r3_cnxa_cift_$t.json --grid "$G" --out sweeps/td_r3_$t.jsonl > /dev/null 2> sweeps/td_r3_$t.err; done
echo DONE > sweeps/tta.done
