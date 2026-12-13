# Common speed benchmark: arm tracing, val crops

Pod pose-b, one NVIDIA RTX A5000 24 GB (driver 595.112.07), container CPU quota 7.65 CPUs (96 visible).
Protocol: `harness/run_predictor.py --bench` unchanged (images decoded in RAM first; clock from the list of
uint8 arrays to returned polylines, `torch.cuda.synchronize()` before stopping; 20 warm-up crops discarded),
driven by `bench_wrap.py` which only adds peak-memory bookkeeping. GPU idle before every run (nvidia-smi saved
in each JSON as `gpu_before`). Each configuration ran twice, in alternating order (r1 forward, r2 reversed).

Crops/s are shown as `r1 / r2`. Best = highest crops/s over batch sizes (r1 / r2). Latency = per-crop
wall time at batch 1. Peak memory = `torch.cuda.max_memory_allocated` over the whole run (max of r1, r2);
nvidia-smi peak (whole device, sampled every 200 ms, includes CUDA context and allocator cache) in brackets.

| configuration | passes | crops timed | b1 | b4 | b8 | b16 | b32 | best crops/s | b1 latency p50 / p90 (ms) | peak GPU mem MiB [smi] | val F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, single pass, fp32 (reference code) (`ours__single_fp32`) | single | 478 | 7.19 / 7.41 | 11.88 / 12.09 | 13.83 / 12.91 | 13.80 / 13.10 | 13.88 / 13.62 | 13.88 / 13.62 | 123.73 / 193.16 ; 120.06 / 188.91 | 3150 [4859] | 0.8012 |
| Ours, single pass, fp16 Hydra (amp) (`ours__single_amp`) | single | 478 | 7.45 / 7.39 | 12.97 / 12.78 | 15.24 / 14.88 | 15.73 / 15.99 | 15.94 / 15.95 | 15.94 / 15.99 | 120.8 / 185.8 ; 121.39 / 189.38 | 3149 [4993] | 0.8014 |
| Ours, 8 dihedral views (`ours__tta8`) | multi (8 views) | 120 | 1.35 / 1.41 | 1.41 / 1.37 | 1.41 / 1.41 | 1.44 / 1.46 | fail / fail | 1.44 / 1.46 | 666.43 / 1073.56 ; 629.6 / 967.25 | 14181 [20101] | 0.8194 |
| YOLO26s-pose, frozen best (`yolo_pose__config`) | multi (8 views) | 478 | 2.89 / 3.44 | 3.27 / 3.63 | 3.29 / 3.54 | 3.48 / 3.50 | 3.75 / 3.65 | 3.75 / 3.65 | 293.03 / 606.35 ; 222.19 / 548.13 | 1075 [2653] | 0.8132 |
| YOLO26s-pose, single pass (`yolo_pose__config_single`) | single | 478 | 48.27 / 45.79 | 65.81 / 57.71 | 70.53 / 62.83 | 72.04 / 68.29 | 73.42 / 69.55 | 73.42 / 69.55 | 18.25 / 29.6 ; 19.4 / 31.33 | 1075 [2521] | 0.7979 |
| Keypoint R-CNN, frozen best (`keypoint_rcnn__config`) | multi (4 views) | 478 | 5.38 / 5.31 | 6.33 / 6.32 | 6.46 / 6.46 | 6.45 / 6.47 | 6.46 / 6.41 | 6.46 / 6.47 | 184.6 / 201.2 ; 190.46 / 194.01 | 1676 [4399] | 0.8173 |
| Keypoint R-CNN, single pass (`keypoint_rcnn__config_single`) | single | 478 | 23.62 / 23.09 | 27.88 / 27.66 | 28.51 / 28.19 | 28.67 / 28.64 | 28.64 / 27.83 | 28.67 / 28.64 | 42.44 / 43.86 ; 43.36 / 45.1 | 1676 [4207] | 0.8050 |
| DeepLabCut DEKR-w32 (frozen best = single) (`dlc__config`) | single | 478 | 9.43 / 9.25 | 28.89 / 28.71 | 42.18 / 41.90 | 48.93 / 48.38 | 46.01 / 47.84 | 48.93 / 48.38 | 101.4 / 113.46 ; 101.75 / 124.73 | 2196 [5383] | 0.7929 |
| Arm instance segmentation (YOLO-seg), frozen best (`armseg__config`) | multi (16 passes: 2 models, 4 flips, sizes 768+640 / 512+640) | 478 | 7.16 / 7.37 | 6.32 / 6.42 | 6.04 / 5.89 | 5.85 / 5.86 | 7.24 / 7.27 | 7.24 / 7.37 | 136.06 / 160.39 ; 131.82 / 155.51 | 9288 [13073] | 0.7968 |
| Arm instance segmentation, single pass (`armseg__config_single`) | single | 478 | 38.48 / 38.58 | 32.94 / 36.08 | 35.86 / 36.48 | 35.58 / 36.48 | 34.24 / 35.41 | 38.48 / 38.58 | 24.18 / 35.02 ; 23.99 / 34.82 | 2241 [3191] | 0.7820 |
| armseg__config_120crops (`armseg__config_120crops`) | ? | 120 | 7.13 / 7.26 | 5.45 / 5.36 | 5.43 / 5.21 | 5.32 / 5.14 | 7.67 / 6.67 | 7.67 / 7.26 | 135.54 / 157.16 ; 132.05 / 157.42 | 9240 [11987] | – |

Val F1 sources:

- `ours__single_fp32`: given (published pipeline, val)
- `ours__single_amp`: bench/val_ours_amp_metrics.json (scored here)
- `ours__tta8`: given (8-view TTA, val)
- `yolo_pose__config`: methods/yolo_pose/final/val_metrics.json
- `yolo_pose__config_single`: methods/yolo_pose/final/val_metrics_single.json
- `keypoint_rcnn__config`: methods/keypoint_rcnn/final/val_metrics.json
- `keypoint_rcnn__config_single`: methods/keypoint_rcnn/final/val_metrics_single.json
- `dlc__config`: methods/dlc/final/val_metrics.json
- `armseg__config`: methods/armseg/final/val_metrics.json
- `armseg__config_single`: methods/armseg/final/val_metrics_single.json
