#!/usr/bin/env bash
# round-4 inference sweeps (no training): CI crop at inference, multi-scale centroid union
M=/workspace/pb/methods/sleap; cd $M
bash code/sweep_cfgs.sh '{"min_score":[0.1,0.15,0.2],"dedup_px":[6,8],"min_nodes":[3,4]}' td_r4_c075final_cift_crop320 td_r4_c075final_cift_crop384
bash code/sweep_cfgs.sh '{"min_score":[0.15,0.2,0.25,0.3],"dedup_px":[6,8,10],"min_nodes":[4]}' td_r4_c075final_cift_ms075_10 td_r4_c075final_cift_ms05_075
echo DONE > sweeps/r4_inf.done
