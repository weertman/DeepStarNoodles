#!/usr/bin/env bash
# round 6: r6_n5b.sh <cen_snap> <ci_snap> <tag>: like r6_n5.sh without the (slow) on-pod union sweep (union_local.py runs locally)
M=/workspace/pb/methods/sleap; cd $M; source code/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
C=$1; I=$2; T=$3
for p in "td_cen_k8_cnx_s075_n5 $C" "td_ci_k8_cnxt_n5 $I"; do set -- $p; [ -d snap/$2 ] || { mkdir -p snap/$2; cp runs/$1/best.ckpt runs/$1/training_config.yaml snap/$2/; }; done
python code/cen_eval.py snap/$C --anchor 5 --thr 0.05 --tol 10,20 --bysize 1 > sweeps/r6_cen_$C.txt 2>&1 &
python - <<PY
import json; c=json.load(open("code/evalcfg/r6_n4best_tta8_raw.json")); c["model_paths"]=["$M/snap/$C","$M/snap/$I"]
json.dump(c,open("code/evalcfg/r6_n5_$T.json","w"))
PY
python code/sweep.py --base code/evalcfg/r6_n5_$T.json --dump raw/n5_$T.pkl --grid '{"score_mode":["centroid","prod"],"min_score":[0.05,0.1,0.15,0.2],"dedup_px":[6],"min_nodes":[3]}' --out sweeps/r6_n5_$T.jsonl > sweeps/r6_n5_$T.log 2>&1
wait; echo DONE >> sweeps/r6_n5_$T.log
