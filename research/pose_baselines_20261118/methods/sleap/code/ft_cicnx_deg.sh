#!/usr/bin/env bash
# round 5: fine-tune the ConvNeXt-T CI (snap/r4_cicnxft6) with resolution-degradation augmentation (p 0.3, 1.5-4x),
# lr 5e-5 -> 1e-6 cosine, 5 x 1000 steps, batch 6, crop 256
M=/workspace/pb/methods/sleap; W=$M/snap/r4_cicnxft6/best.ckpt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DEGRADE_P=0.3 DEGRADE_MAX=4
bash $M/code/run.sh td_ci_k8_cnxt_deg $M/code/cfg/td_ci_k8_cnxt_v1.yaml model_config.pretrained_backbone_weights=$W model_config.pretrained_head_weights=$W \
  trainer_config.train_data_loader.batch_size=6 trainer_config.val_data_loader.batch_size=6 \
  trainer_config.optimizer.lr=0.00005 trainer_config.max_epochs=5 \
  trainer_config.lr_scheduler.cosine_annealing_warmup.warmup_epochs=1 trainer_config.lr_scheduler.cosine_annealing_warmup.eta_min=1e-6 \
  trainer_config.early_stopping.patience=5 trainer_config.train_data_loader.num_workers=3
