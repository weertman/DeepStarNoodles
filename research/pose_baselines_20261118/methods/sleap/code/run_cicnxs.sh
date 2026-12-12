#!/usr/bin/env bash
# round 5: ConvNeXt-Small (ImageNet) centered-instance model, n4 anchor, crop 256, batch 6, 30 x 1000 steps
M=/workspace/pb/methods/sleap; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash $M/code/run.sh td_ci_k8_cnxs_v1 $M/code/cfg/td_ci_k8_cnxs_v1.yaml trainer_config.train_data_loader.batch_size=6 \
  trainer_config.val_data_loader.batch_size=6 trainer_config.train_data_loader.num_workers=2 trainer_config.max_epochs=30 "$@"
