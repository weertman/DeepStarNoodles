#!/usr/bin/env bash
# round-3 diagnostics: late ConvNeXt centroid sweep, tip-CI ceiling, CI robustness to anchor error
M=/workspace/pb/methods/sleap; cd $M; source code/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
mkdir -p diag3 sweeps
snap() { rm -rf snap/$2; mkdir -p snap/$2; cp runs/$1/best.ckpt runs/$1/training_config.yaml snap/$2/; }
sc() { (cd /workspace/pb && python harness/score.py --pred $1 --split val --out ${1%.json}.metrics.json >/dev/null && python -c "import json;m=json.load(open('${1%.json}.metrics.json'));print('$1',m['precision'],m['recall'],m['f1'],m['group_macro_f1'])"); }
snap td_cen_k8_cnx_s05_v1 r3_cnx_a
python - <<'PY'
import json; c=json.load(open('code/evalcfg/td_r2_cnxlate2_ciftfinal.json')); c['model_paths'][0]='/workspace/pb/methods/sleap/snap/r3_cnx_a'; json.dump(c,open('code/evalcfg/td_r3_cnxa_ciftfinal.json','w'))
PY
python code/sweep.py --base code/evalcfg/td_r3_cnxa_ciftfinal.json --grid '{"min_score":[0.15,0.2,0.25,0.3],"dedup_px":[6,8,10],"min_nodes":[3,4]}' --out sweeps/td_r3_cnxa_ciftfinal.jsonl > /dev/null 2> sweeps/td_r3_cnxa.err
snap td_citip_k8_v1 r3_citip_a
python code/oracle.py gtcen --ci snap/r3_citip_a --thr 0.1 --out diag3/gt_citip.json 2>/dev/null; sc $M/diag3/gt_citip.json
for j in "5 0" "10 0" "10 1" "20 1"; do set -- $j
python code/oracle.py gtcen --ci snap/r2_cift_final --thr 0.1 --jitter $1 --along $2 --out diag3/gt_cift_j$1_a$2.json 2>/dev/null; sc $M/diag3/gt_cift_j$1_a$2.json; done
echo DONE
