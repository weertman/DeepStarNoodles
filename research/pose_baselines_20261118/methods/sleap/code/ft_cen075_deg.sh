#!/usr/bin/env bash
# round 5: fine-tune the best centroid (ConvNeXt-T, scale 0.75, snap/r3_c075_final) with resolution-degradation
# augmentation (p 0.3, factor 1.5-4), lr 5e-5 cosine, 8 epochs, batch 4 (batch 6 OOMed beside the Small centroid run + a sweep)
M=/workspace/pb/methods/sleap; W=$M/snap/r3_c075_final/best.ckpt; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DEGRADE_P=0.3 DEGRADE_MAX=4
bash $M/code/run.sh td_cen_k8_cnx_s075_deg $M/code/cfg/td_cen_k8_cnx_s05_v1.yaml data_config.preprocessing.scale=0.75 \
  model_config.pretrained_backbone_weights=$W model_config.pretrained_head_weights=$W \
  trainer_config.train_data_loader.batch_size=4 trainer_config.val_data_loader.batch_size=4 trainer_config.train_data_loader.num_workers=3 \
  trainer_config.optimizer.lr=0.00005 trainer_config.max_epochs=8 \
  trainer_config.lr_scheduler.cosine_annealing_warmup.warmup_epochs=1 trainer_config.lr_scheduler.cosine_annealing_warmup.eta_min=1e-6 \
  trainer_config.early_stopping.patience=20
