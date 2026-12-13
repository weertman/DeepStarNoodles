#!/usr/bin/env bash
# round 4: fine-tune the n4 ConvNeXt-T centroid (snap/r3_c075_final, trained at scale 0.5 then 0.75) at input scale 1.0:
# short arms (recall worst) get the full 512 px; batch 4, lr 5e-5 cosine.
M=/workspace/pb/methods/sleap; W=$M/snap/r3_c075_final/best.ckpt; E=${1:-10}; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash $M/code/run.sh td_cen_k8_cnx_s10_ft $M/code/cfg/td_cen_k8_cnx_s05_v1.yaml data_config.preprocessing.scale=1.0 \
  model_config.pretrained_backbone_weights=$W model_config.pretrained_head_weights=$W \
  trainer_config.train_data_loader.batch_size=4 trainer_config.val_data_loader.batch_size=4 trainer_config.train_data_loader.num_workers=4 \
  trainer_config.optimizer.lr=0.00005 trainer_config.max_epochs=$E \
  trainer_config.lr_scheduler.cosine_annealing_warmup.warmup_epochs=1 trainer_config.lr_scheduler.cosine_annealing_warmup.eta_min=1e-6 \
  trainer_config.early_stopping.patience=$E
