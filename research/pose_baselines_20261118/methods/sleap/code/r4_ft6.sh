#!/usr/bin/env bash
# round 4: snapshot the cosine-fine-tuned ConvNeXt CI, GT-anchor ceiling, then pipeline sweeps (no TTA, TTA x8)
M=/workspace/pb/methods/sleap; cd $M; source code/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
mkdir -p snap/r4_cicnxft6; cp runs/td_ci_k8_cnxt_ft6/best.ckpt runs/td_ci_k8_cnxt_ft6/training_config.yaml snap/r4_cicnxft6/
python code/oracle.py gtcen --ci snap/r4_cicnxft6 --out evals/oracle/r4_cicnxft6.json > /dev/null 2> evals/oracle/r4_cicnxft6.err
(cd /workspace/pb && python harness/score.py --pred $M/evals/oracle/r4_cicnxft6.json --split val --out $M/evals/oracle/r4_cicnxft6.metrics.json > /dev/null)
python -c "import json;m=json.load(open('evals/oracle/r4_cicnxft6.metrics.json'));print('ORACLE r4_cicnxft6',m['precision'],m['recall'],m['f1'],m['group_macro_f1'],m['chamfer_median_px'])"
bash code/sweep_cfgs.sh '{"min_score":[0.1,0.15,0.2,0.25],"dedup_px":[6,8],"min_nodes":[3,4]}' td_r4_c075final_cicnxft6_tta1 td_r4_c075final_cicnxft6_tta8
echo DONE
