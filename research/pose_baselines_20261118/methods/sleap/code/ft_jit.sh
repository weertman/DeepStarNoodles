#!/usr/bin/env bash
# ft_jit.sh <exp_id> <translate_frac> [epochs]: fine-tune the n4 CI (snap/r2_cift_final) with anchor jitter = translation
# augmentation of the instance inside the oversized crop (crop centre stays at the anchor), lr 1e-4 cosine.
M=/workspace/pb/methods/sleap; W=$M/snap/r2_cift_final/best.ckpt; E=${3:-15}
bash $M/code/run.sh $1 $M/code/cfg/td_ci_k8_v1.yaml model_config.pretrained_backbone_weights=$W model_config.pretrained_head_weights=$W \
  data_config.augmentation_config.geometric.translate_width=$2 data_config.augmentation_config.geometric.translate_height=$2 \
  data_config.augmentation_config.geometric.translate_p=1.0 \
  trainer_config.optimizer.lr=0.0001 trainer_config.max_epochs=$E \
  trainer_config.lr_scheduler.cosine_annealing_warmup.warmup_epochs=1 trainer_config.lr_scheduler.cosine_annealing_warmup.eta_min=1e-6 \
  trainer_config.early_stopping.patience=$E trainer_config.train_data_loader.num_workers=3
