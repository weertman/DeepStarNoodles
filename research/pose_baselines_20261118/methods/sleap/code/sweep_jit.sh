#!/usr/bin/env bash
# sweep_jit.sh <tag> : snapshot last.ckpt of both jitter CI fine-tunes and sweep them with the r3_cnx_a centroid
M=/workspace/pb/methods/sleap; cd $M; source code/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
T=$1; G='{"min_score":[0.15,0.2,0.25,0.3,0.35],"dedup_px":[8],"min_nodes":[3,4]}'
for j in jit03 jit06; do
  rm -rf snap/r3_${j}_$T; mkdir -p snap/r3_${j}_$T; cp runs/td_ci_k8_$j/${CK:-last}.ckpt snap/r3_${j}_$T/best.ckpt; cp runs/td_ci_k8_$j/training_config.yaml snap/r3_${j}_$T/
  python - <<PY
import json; c=json.load(open('code/evalcfg/td_r3_cnxa_ciftfinal.json')); c['model_paths'][1]='$M/snap/r3_${j}_$T'
json.dump(c,open('code/evalcfg/td_r3_cnxa_${j}_$T.json','w'))
PY
  python code/sweep.py --base code/evalcfg/td_r3_cnxa_${j}_$T.json --grid "$G" --out sweeps/td_r3_${j}_$T.jsonl > /dev/null 2> sweeps/td_r3_${j}_$T.err
done
echo DONE > sweeps/jit_$T.done
