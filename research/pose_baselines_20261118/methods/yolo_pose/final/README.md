# yolo_pose: frozen baseline (Ultralytics YOLO26s-pose, one arm = one object with 12 keypoints)

## The method in plain words

Every arm of the central star is one object for a standard YOLO pose detector. The object's 12 keypoints are
spaced evenly along the arm from base to tip, and its box is the arm's extent plus a 6-px margin. The network
(Ultralytics YOLO26s-pose, COCO-pose pretrained) predicts a score, a box and 12 keypoints per arm. The output
polyline is the 12 keypoints joined by straight segments.

At inference (`predictor.py`, all inside `predict()`):
1. A 64-px grey (114) border goes around the 512 x 512 crop (640 x 640 canvas). The canvas runs at imgsz 800,
   which keeps the 1.25x pixel scale used in training. The border adds no information, but it raised single-view
   F1 by about 0.011 for every model tested, mostly on short arms.
2. The canvas runs in all 8 dihedral views: identity, flips and transposes. All views of all images in a call go
   through the network together, in chunks of 32 images.
3. Candidates from the 8 views are clustered greedily when their symmetric Chamfer distance is below 6 px, with at
   most one member per view. The fused score is the sum of member scores divided by 8. The fused keypoints are the
   score-weighted mean.
4. Each score is divided by (mean of the crop's top 3 fused scores)^0.25. The predictor then keeps arms scoring at
   least 0.35 and drops an arm whose Chamfer distance to a higher-scoring kept arm is below 7 px.

Training used only `train` and was selected on `val`. Labels were built from `arms_gt` (12 points by arc length,
base to tip). Ignore polygons were filled grey in training images only. Each training crop had an x<->y
transposed copy, so the flips cover all 8 dihedral views.

## Frozen experiment: e011-pad64-tta8-rel

Training chain (all yolo26s-pose, K = 12, imgsz 640):
- e001: COCO-pose -> 40 epochs on `k12_gi_T` (SGD defaults, batch 16).
- e012: e001 -> 50 epochs, AdamW lr0 1e-3, warmup 0.5, close_mosaic 10, `kpt_oks_sigmas` 0.2 (default 1/K),
  pose loss gain 24.
- e011: e012 -> 25 epochs on `k12_gi_TR`, which adds 3 copies of every crop rotated by random 15-75 degree angles
  with recomputed boxes. Same recipe, close_mosaic 5.

Inference settings are in `config.json`: pad 64, tta 8, merge_px 6, kp mean, min_raw 0.01, NMS head (iou 0.7),
rel_k 3, rel_b 0.25, conf 0.35, dedup_px 7, fp16 and chunk 32. The checkpoint is
`weights/best.pt` (22.9 MB, sha256 ae057efb...c2b345), identical to `runs/e011/weights/best.pt` on pose-a.

## Validation metrics (478 crops, 4,801 arms)

| | precision | recall | F1 | group-macro F1 | F1 3-7 arms | F1 8-12 | F1 13+ | median Chamfer |
|---|---|---|---|---|---|---|---|---|
| best.json (code/predictor.py, round 7) | 0.8556 | 0.7753 | 0.8135 | 0.7512 | 0.691 | 0.783 | 0.913 | 2.57 px |
| **this final predictor** (run_predictor + score.py) | **0.8557** | **0.7746** | **0.8132** | **0.7503** | 0.690 | 0.783 | 0.913 | 2.57 px |
| our pipeline (target) | 0.820 | 0.784 | 0.801 | 0.751 | 0.692 | 0.762 | 0.908 | 2.73 px |

The final predictor scores 0.0003 F1 below best.json, within the 0.003 tolerance. The only change from
`code/predictor.py` is batching: the 8 views now go through the network in one forward pass instead of one pass
per view. In fp16 this moves keypoints slightly (median 0.03 px) and changes the number of arms in 8 of 478 crops
(4,346 arms against 4,350).

## Speed (preliminary, `prelim_timing.json`)

`run_predictor.py --bench` on all 478 val crops, on pose-a's RTX A5000. The GPU was shared during the run: a
keypoint_rcnn training ran at 80-100 % GPU utilisation, together with a short evaluation job of its own, and the
container has 7.65 CPUs. Results: 2.5 crops/s at batch 1 (latency p50 319 ms, p90 672 ms), 3.0 crops/s at batch
8 and 2.8 crops/s at batch 32. My process peaked at about 2.4 GB of GPU memory. Each crop costs 8 network passes
at 800 px plus CPU work: ultralytics preprocessing and the Python fusion loop. The throughput is probably limited
by the shared CPU, not the GPU. Cheaper settings that were measured on val: x4 views, F1 0.807 at about half the
cost; one view with the border, F1 0.798 at about 1/8 of the cost.

## Environment

`setup_env.sh` creates `/workspace/pb/methods/yolo_pose/venv` (override with `VENV=...`) with python 3.11 and the
exact pip freeze in `requirements.lock.txt`: torch 2.15.0+cu132, torchvision 0.29.2, ultralytics 8.4.215,
numpy 2.4.6 and opencv-python 5.1.0.95. torch 2.15.0 is published only as CUDA 13.2 and CPU builds, so the
**host driver must be >= 580**. The script checks this and stops if the driver is older. The container's CUDA
12.8 toolkit is not used. I tested the script on pose-a, a CUDA 12.8 image with driver 595, into a scratch venv
(`setup_env_test.log`). The versions matched and the predictor smoke test passed.

Run:

    cd /workspace/pb && methods/yolo_pose/venv/bin/python harness/run_predictor.py \
        --predictor methods/yolo_pose/final/predictor.py --config methods/yolo_pose/final/config.json \
        --labels data/val.jsonl --out preds.json

The predictor resolves `weights` as an absolute path, then relative to `/workspace/pb`, then from this folder's
`weights/`. The local copy therefore works without editing the config. Ultralytics prints a deprecation warning
for `half` on every call; this does not affect the output.

## Campaign totals

- 72 logged experiments in `../results.jsonl`: training runs, checkpoint snapshots, inference and
  post-processing variants, ensembles and probes. These include 13 training runs, 4 of them aborted or OOM-killed.
- About 30 GPU hours on the shared A5000: 26.3 h of training wall time (from each run's results.csv, including
  aborted runs), about 3.5 h of inference sweeps, and about 0.3 h for this freeze. The GPU was shared with
  keypoint_rcnn throughout, so these hours are wall time on a contended GPU.

## What mattered (val F1)

In order of effect:
- TTA over dihedral views: +0.015 to +0.02.
- 64-px grey border: +0.011 to +0.014.
- OKS sigma 0.2 with pose gain 24: +0.008 single view.
- Longer training: +0.003 to +0.009.
- Rotated training copies: +0.002.
- Per-crop relative score: F1 unchanged, group-macro F1 +0.008.

No effect, or worse:
- NMS-free head against NMS, and the NMS IoU.
- Smoothing.
- Scale TTA and rotation TTA.
- Ensembles: at most +0.002 at 2x the cost.
- Distal-only boxes: worse.
- yolo26m at the schedules that fit the campaign.
- Rescoring by agreement between views.
- Length-dependent or disc-distance rescoring.

## Known failure modes

- **Crops with few arms (3-7 arms, F1 0.69).** Many are whole-tank `starseg` frames where the annotated star is
  only partly visible, at the frame edge or edge-on at the tank wall, while a neighbour is fully visible. The
  model traces the neighbour, so these crops score F1 = 0. The 18 val crops with ignore polygons have the same
  problem.
- **Short arms.** Arms under 40 px have recall of about 0.36, even with the border and TTA. Short, stubby arms
  folded next to the disc get low scores. The assigner scales score targets by keypoint OKS over box area, so
  small objects get low targets.
- **Calibration, not localisation, limits recall.** Most missed arms have a raw candidate within 8 px, but its
  score is below the threshold.
- **Blurry `starseg_lab` side views** with arms packed in parallel a few px apart. These cause near-miss false
  positives (8-14 px Chamfer): arms too long or too short, or offset sideways by about 10 px.
- **Tiny stars** (extent under 128 px in a letterboxed frame). All arms are missed.
- **Output has exactly 12 straight-line points per arm.** Strongly curled arms are approximated coarsely.
- **Inference cost.** 8 views at 800 px plus Python fusion make this predictor slow (about 3 crops/s on a shared
  A5000).

## Files

`predictor.py` is self-contained: a trimmed copy of `../code/predictor.py` and `../code/postproc.py` with the
same arithmetic. The folder also holds `config.json`, `setup_env.sh`, `requirements.lock.txt` and
`weights/best.pt`. The verification outputs are `val_preds.json`, `val_metrics.json` and `val_run.log`. The
timing outputs are `prelim_timing.json`, `bench.log` and `bench_gpu_samples.log`, which samples nvidia-smi every
15 s during the benchmark.

## Base version (what the paper reports)

One trained model, one network pass per crop: no dihedral TTA, no ensemble, no weight averaging, no multi-scale.
Among the trained single models, e012 has the best single-pass val F1 (e011, the frozen TTA model, is 0.0014 lower
single pass; e014 yolo26m 0.789; e009 0.784). The base version is therefore the **e012 checkpoint**
(`weights_base/e012_best.pt`, sha256 13d551e8...b701e8, = `runs/e012/weights/best.pt` on pose-a: e001 -> 50 epochs,
AdamW, OKS sigma 0.2, pose gain 24) run through the unchanged `predictor.py` with `config_base.json`: 64-px grey
border (imgsz 800, same pixel scale), identity view only (tta 1), NMS head iou 0.7, conf 0.40, Chamfer dedup 7 px,
no relative score (it has no effect with one view). conf and dedup were chosen on val. **Precision: fp16** (`half`).

| | precision | recall | F1 | group-macro F1 | F1 3-7 arms | F1 8-12 | F1 13+ | median Chamfer |
|---|---|---|---|---|---|---|---|---|
| **base version** (run_predictor + score.py) | **0.8546** | **0.7507** | **0.7993** | **0.7319** | 0.672 | 0.768 | 0.903 | 2.64 px |

Files: `config_base.json`, `weights_base/`, `val_preds_base.json`, `val_metrics_base.json`, `test_preds_base.json`
(label-free test crops, 553 uids, not scored), logs `val_base_run.log`, `test_base_run.log`, script `base_run.sh`.
The pod's system python3 currently lacks scipy, so val was scored with the method venv's python (same score.py).

    cd /workspace/pb && methods/yolo_pose/venv/bin/python harness/run_predictor.py \
        --predictor methods/yolo_pose/final/predictor.py --config methods/yolo_pose/final/config_base.json \
        --labels data/val.jsonl --out preds.json
