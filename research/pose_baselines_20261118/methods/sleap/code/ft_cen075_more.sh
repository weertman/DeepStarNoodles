#!/usr/bin/env bash
# round 5 (for round 6): ft_cen075_more.sh <exp_id> [overrides...]: continue the best centroid (ConvNeXt-T, scale 0.75,
# snap/r3_c075_final) with a second cosine cycle, lr 3e-5 -> 1e-6, 16 epochs, batch 4
M=/workspace/pb/methods/sleap; W=$M/snap/r3_c075_final/best.ckpt; E=$1; shift; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash $M/code/run.sh $E $M/code/cfg/td_cen_k8_cnx_s05_v1.yaml data_config.preprocessing.scale=0.75 \
  model_config.pretrained_backbone_weights=$W model_config.pretrained_head_weights=$W \
  trainer_config.train_data_loader.batch_size=4 trainer_config.val_data_loader.batch_size=4 trainer_config.train_data_loader.num_workers=3 \
  trainer_config.optimizer.lr=0.00003 trainer_config.max_epochs=16 \
  trainer_config.lr_scheduler.cosine_annealing_warmup.warmup_epochs=1 trainer_config.lr_scheduler.cosine_annealing_warmup.eta_min=1e-6 \
  trainer_config.early_stopping.patience=16 "$@"
