#!/bin/bash
# August CI model alone (sleap-nn then crops around ground-truth centroids = mean of the 20 nodes), and the
# August centroid model alone (anchor detection only). CPU, val split, no training.
cd $HOME/Documents/DeepNoodleTracker
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
taskset -c 0-15 .venv-sleap/bin/sleap-nn predict -i runs/sleap_noodle_benchmark/dataset_512/validation.slp \
  -o $CAMPAIGN/analysis/sleap_history/reinfer/val_ci_gtcentroid_pt005.slp --device cpu --batch_size 4 --max_instances 64 --peak_threshold 0.05 \
  -m runs/sleap_noodle_benchmark/full_training_20ep/centered_instance/topdown_centered_instance/best.ckpt --only_labeled_frames > $CAMPAIGN/analysis/sleap_history/reinfer/val_ci_gtcentroid.log 2>&1
taskset -c 0-15 .venv-sleap/bin/sleap-nn predict -i runs/sleap_noodle_benchmark/dataset_512/validation.slp \
  -o $CAMPAIGN/analysis/sleap_history/reinfer/val_centroid_only_pt005.slp --device cpu --batch_size 4 --max_instances 64 --peak_threshold 0.05 \
  -m runs/sleap_noodle_benchmark/full_training_20ep/centroid/topdown_centroid/best.ckpt --only_labeled_frames > $CAMPAIGN/analysis/sleap_history/reinfer/val_centroid_only.log 2>&1
