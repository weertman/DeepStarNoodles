#!/usr/bin/env bash
# round 6: r6_oracle.sh <run> <snap>: snapshot best.ckpt of a CI run and score its GT-anchor ceiling (oracle.py gtcen, thr 0.05)
M=/workspace/pb/methods/sleap; cd $M; source code/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
mkdir -p snap/$2 evals/oracle; cp runs/$1/best.ckpt runs/$1/training_config.yaml snap/$2/
python code/oracle.py gtcen --ci snap/$2 --thr 0.05 --out evals/oracle/$2.json > /dev/null 2> evals/oracle/$2.err
(cd /workspace/pb && python harness/score.py --pred $M/evals/oracle/$2.json --split val --out $M/evals/oracle/$2.metrics.json > /dev/null)
python -c "import json;m=json.load(open('evals/oracle/$2.metrics.json'));print('ORACLE $2',m['precision'],m['recall'],m['f1'],m['group_macro_f1'],m['chamfer_median_px'],{k:v['f1'] for k,v in m['by_arm_count'].items()})"
