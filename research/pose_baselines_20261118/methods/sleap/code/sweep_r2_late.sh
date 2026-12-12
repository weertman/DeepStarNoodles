#!/usr/bin/env bash
# round-2 late sweeps: wait for the CI fine-tune to finish, snapshot, sweep both pipelines
M=/workspace/pb/methods/sleap; cd $M; source code/env.sh; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^EXIT" runs/td_ci_k8_v1_ft/train.log; do sleep 20; done
snap() { rm -rf snap/$2; mkdir -p snap/$2; cp runs/$1/best.ckpt runs/$1/training_config.yaml snap/$2/; }
snap td_ci_k8_v1_ft r2_cift_final; snap td_cen_k8_cnx_s05_v1 r2_cnx_late
G='{"min_score":[0.1,0.15,0.2,0.25,0.3],"dedup_px":[6,8,10]}'
python code/sweep.py --base code/evalcfg/td_r2_cnx_ciftfinal.json --grid "$G" --out sweeps/td_r2_cnx_ciftfinal.jsonl > /dev/null 2> sweeps/td_r2_cnx_ciftfinal.err
snap td_centip_k8_s05_v1 r2_centip_late; snap td_citip_k8_v1 r2_citip_late
python code/sweep.py --base code/evalcfg/td_r2_tip_late.json --grid "$G" --out sweeps/td_r2_tip_late.jsonl > /dev/null 2> sweeps/td_r2_tip_late.err
echo DONE > sweeps/r2_late.done
