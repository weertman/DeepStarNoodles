#!/usr/bin/env bash
# ft_ci384.sh <exp_id> <crop> [epochs] [batch]: fine-tune the n4 UNet CI (snap/r2_cift_final) on larger crops so the
# base of long arms (>~220 px, anchor n4 sits 0.57 L from the base) is inside the crop. lr 1e-4 cosine.
M=/workspace/pb/methods/sleap; W=$M/snap/r2_cift_final/best.ckpt; E=${3:-15}; BS=${4:-8}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash $M/code/run.sh $1 $M/code/cfg/td_ci_k8_v1.yaml model_config.pretrained_backbone_weights=$W model_config.pretrained_head_weights=$W \
  data_config.preprocessing.crop_size=$2 \
  trainer_config.train_data_loader.batch_size=$BS trainer_config.val_data_loader.batch_size=$BS \
  trainer_config.optimizer.lr=0.0001 trainer_config.max_epochs=$E \
  trainer_config.lr_scheduler.cosine_annealing_warmup.warmup_epochs=1 trainer_config.lr_scheduler.cosine_annealing_warmup.eta_min=1e-6 \
  trainer_config.early_stopping.patience=$E trainer_config.train_data_loader.num_workers=3
