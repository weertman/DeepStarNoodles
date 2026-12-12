#!/usr/bin/env bash
# ConvNeXt-T (ImageNet) centered-instance model, n4 anchor, crop 256, batch 6 (fits beside the scale-0.75 centroid run)
M=/workspace/pb/methods/sleap; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash $M/code/run.sh td_ci_k8_cnxt_r3 $M/code/cfg/td_ci_k8_cnxt_v1.yaml trainer_config.train_data_loader.batch_size=6 \
  trainer_config.val_data_loader.batch_size=6 trainer_config.train_data_loader.num_workers=3 trainer_config.max_epochs=40
