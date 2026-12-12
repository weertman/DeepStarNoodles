#!/usr/bin/env bash
# wait for the scale-0.75 centroid run, snapshot its final (annealed) last.ckpt, sweep with CI TTA 1/2/8
M=/workspace/pb/methods/sleap; cd $M; source code/env.sh
until grep -q "^EXIT" runs/td_cen_k8_cnx_s075_ft/train.log; do sleep 15; done
rm -rf snap/r3_c075_final; mkdir -p snap/r3_c075_final; cp runs/td_cen_k8_cnx_s075_ft/last.ckpt snap/r3_c075_final/best.ckpt; cp runs/td_cen_k8_cnx_s075_ft/training_config.yaml snap/r3_c075_final/
python - <<PY
import json; b=json.load(open('code/evalcfg/td_r3_c075mid_ciftfinal.json')); b['model_paths'][0]='$M/snap/r3_c075_final'
for t in (1,2,8): d=dict(b); d['tta_ci']=t; json.dump(d,open(f'code/evalcfg/td_r3_c075final_cift_tta1{t}.json','w'))
PY
bash code/sweep_cfgs.sh '{"min_score":[0.1,0.15,0.2,0.25],"dedup_px":[6,8],"min_nodes":[3,4]}' td_r3_c075final_cift_tta18 td_r3_c075final_cift_tta12 td_r3_c075final_cift_tta11
echo DONE > sweeps/final_r3.done
