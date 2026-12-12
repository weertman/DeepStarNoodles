#!/bin/bash
# Round 7: BUCTD conditional top-down arm refiner, DLC ctd_prenet_rtmpose_m (CondPreNet + CSPNeXt-m + RTMCC head),
# shuffle 7 (created in round 2 by make_project.py --net ctd_prenet_rtmpose_m). Conditions in training come
# from DLC's generative sampler (PoseFix/BUCTD synthetic errors around the GT arm), sped up by fast_gensample.py
# (same distribution). One 256x256 crop per arm (bbox of the condition + 20 px margin).
# Run on pose-c from /workspace/pb/methods/dlc.
EXP=${EXP:-r7_ctd_m}
mkdir -p runs/$EXP
DLC_FAST_GS=1 OMP_NUM_THREADS=1 venv/bin/python code/train.py --proj runs/projK8 --shuffle 7 --epochs ${EPOCHS:-20} --batch 32 \
  --save-epochs 2 \
  --set runner.optimizer.params.lr=0.00001 \
  --set "runner.scheduler.params.milestones=${MILESTONES:-[1,14,18]}" \
  --set 'runner.scheduler.params.lr_list=[[0.001],[0.0001],[0.00001]]' \
  --set runner.snapshots.max_snapshots=12 \
  --set train_settings.dataloader_workers=${WORKERS:-6} \
  --set "data.train.gaussian_noise=${GNOISE:-12.75}" \
  > runs/$EXP/train.log 2>&1
