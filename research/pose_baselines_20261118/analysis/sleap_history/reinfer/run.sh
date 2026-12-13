#!/bin/bash
# CPU re-inference of the August 2026 top-down SLEAP models on the validation split (no training).
cd $HOME/Documents/DeepNoodleTracker
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
for src in dataset dataset_512; do
  /usr/bin/time -v taskset -c 0-15 .venv-sleap/bin/sleap-nn predict -i runs/sleap_noodle_benchmark/$src/validation.slp \
    -o $CAMPAIGN/analysis/sleap_history/reinfer/val_topdown_${src}_pt005.slp --device cpu --batch_size 4 --max_instances 32 --peak_threshold 0.05 \
    --min_instance_peaks 0 -m runs/sleap_noodle_benchmark/full_training_20ep/centroid/topdown_centroid/best.ckpt -m runs/sleap_noodle_benchmark/full_training_20ep/centered_instance/topdown_centered_instance/best.ckpt \
    --only_labeled_frames > $CAMPAIGN/analysis/sleap_history/reinfer/val_topdown_${src}_pt005.log 2>&1
done
