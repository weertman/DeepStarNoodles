#!/usr/bin/env bash
# ft_cicnx.sh <exp_id> <init_snap> [epochs]: cosine fine-tune of the ConvNeXt-T CI (constant lr 1e-4 run stopped early),
# lr 1e-4 -> 1e-6, batch 6, crop 256 (same recipe that took the UNet CI oracle from 0.888 to 0.912)
M=/workspace/pb/methods/sleap; W=$M/snap/$2/best.ckpt; E=${3:-15}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash $M/code/run.sh $1 $M/code/cfg/td_ci_k8_cnxt_v1.yaml model_config.pretrained_backbone_weights=$W model_config.pretrained_head_weights=$W \
  trainer_config.train_data_loader.batch_size=6 trainer_config.val_data_loader.batch_size=6 \
  trainer_config.optimizer.lr=0.0001 trainer_config.max_epochs=$E \
  trainer_config.lr_scheduler.cosine_annealing_warmup.warmup_epochs=1 trainer_config.lr_scheduler.cosine_annealing_warmup.eta_min=1e-6 \
  trainer_config.early_stopping.patience=$E trainer_config.train_data_loader.num_workers=3
