#!/usr/bin/env bash
# sweep_cfgs.sh <grid-json> <cfg-name>...   (cfg names under code/evalcfg without .json; results in sweeps/<name>.jsonl)
M=/workspace/pb/methods/sleap; cd $M; source code/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
G=$1; shift
for t in "$@"; do python code/sweep.py --base code/evalcfg/$t.json --grid "$G" --out sweeps/$t.jsonl > /dev/null 2> sweeps/$t.err; done
echo DONE >> sweeps/cfgs.done
