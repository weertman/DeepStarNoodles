#!/usr/bin/env bash
# fine-tune the n4 ConvNeXt-T centroid (trained at input scale 0.5) at input scale 0.75: short arms get 1.5x the pixels.
M=/workspace/pb/methods/sleap; W=$M/snap/r3_cnx_b/best.ckpt; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash $M/code/run.sh td_cen_k8_cnx_s075_ft $M/code/cfg/td_cen_k8_cnx_s05_v1.yaml data_config.preprocessing.scale=0.75 \
  model_config.pretrained_backbone_weights=$W model_config.pretrained_head_weights=$W \
  trainer_config.train_data_loader.batch_size=8 trainer_config.val_data_loader.batch_size=8 trainer_config.train_data_loader.num_workers=3 \
  trainer_config.optimizer.lr=0.00005 trainer_config.max_epochs=20 \
  trainer_config.lr_scheduler.cosine_annealing_warmup.warmup_epochs=1 trainer_config.lr_scheduler.cosine_annealing_warmup.eta_min=1e-6 \
  trainer_config.early_stopping.patience=20
