#!/usr/bin/env bash
# round 6: second anchor node. ft_n5.sh cen|ci <exp_id> [epochs]
#  cen: n5 centroid, fine-tuned from the best n4 centroid (snap/r3_c075_final; ConvNeXt-T, scale 0.75), lr 5e-5 cosine, batch 4
#  ci : n5-anchored centered-instance model, fine-tuned from the best n4 CI (snap/r4_cicnxft6; ConvNeXt-T, crop 256), lr 1e-4 cosine, batch 6
# n5 sits 5/7 along the arm, where neighbouring arms are further apart than at n4; 98% of val arms fit a 256 crop around n5.
M=/workspace/pb/methods/sleap; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; E=${3:-8}
if [ "$1" = cen ]; then W=$M/snap/r3_c075_final/best.ckpt
bash $M/code/run.sh $2 $M/code/cfg/td_cen_k8_cnx_s05_v1.yaml data_config.preprocessing.scale=0.75 \
  model_config.head_configs.centroid.confmaps.anchor_part=n5 \
  model_config.pretrained_backbone_weights=$W model_config.pretrained_head_weights=$W \
  trainer_config.train_data_loader.batch_size=4 trainer_config.val_data_loader.batch_size=4 trainer_config.train_data_loader.num_workers=3 \
  trainer_config.optimizer.lr=0.00005 trainer_config.max_epochs=$E \
  trainer_config.lr_scheduler.cosine_annealing_warmup.warmup_epochs=1 trainer_config.lr_scheduler.cosine_annealing_warmup.eta_min=1e-6 \
  trainer_config.early_stopping.patience=$E
else W=$M/snap/r4_cicnxft6/best.ckpt
bash $M/code/run.sh $2 $M/code/cfg/td_ci_k8_cnxt_v1.yaml model_config.head_configs.centered_instance.confmaps.anchor_part=n5 \
  model_config.pretrained_backbone_weights=$W model_config.pretrained_head_weights=$W \
  trainer_config.train_data_loader.batch_size=6 trainer_config.val_data_loader.batch_size=6 \
  trainer_config.optimizer.lr=0.0001 trainer_config.max_epochs=$E \
  trainer_config.lr_scheduler.cosine_annealing_warmup.warmup_epochs=1 trainer_config.lr_scheduler.cosine_annealing_warmup.eta_min=1e-6 \
  trainer_config.early_stopping.patience=$E trainer_config.train_data_loader.num_workers=3
fi
