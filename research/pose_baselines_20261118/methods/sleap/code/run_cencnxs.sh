#!/usr/bin/env bash
# round 4: ImageNet ConvNeXt-Small n4 centroid at input scale 0.75 (the centroid is the bottleneck; Tiny > UNet)
M=/workspace/pb/methods/sleap; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash $M/code/run.sh td_cen_k8_cnxs_s075_v1 $M/code/cfg/td_cen_k8_cnxs_s075_v1.yaml "$@"
