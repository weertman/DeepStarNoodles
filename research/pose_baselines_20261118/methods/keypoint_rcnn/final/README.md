# Keypoint R-CNN arm baseline (frozen 2026-11-19)

## Method in plain words

Each arm of the central star is treated as one object instance of a single class, "arm". An instance is a box
around the arm plus K = 12 keypoints spaced evenly by arc length along the arm, from base to tip. A standard
torchvision Keypoint R-CNN (two-stage detector: a region proposal network, a box head and a keypoint heatmap
head on a feature pyramid) detects every arm and predicts its 12 keypoints. The output polyline of an arm is its
12 keypoints in order.

Only the task encoding and the standard knobs are adapted:

- Network: torchvision 0.22.1 `keypointrcnn_resnet50_fpn` with the ResNet-50 body replaced by the ImageNet
  ResNeXt-101 32x8d body (torchvision weights). The FPN, RPN conv and box/keypoint heads start from the COCO
  keypoint weights. There is a new RPN head with 5 aspect ratios (0.25 to 4, for long thin arms) and a new
  12-keypoint predictor. Input is 512 px, the crop as given.
- Labels: box = bounding box of the arm centreline padded 8 px. Keypoints come from the Chaikin-smoothed
  `arms_raw`. Neighbouring stars are left as background; `ignore` polygons are not used.
- Keypoint RoIs are enlarged by 0.1 x max(w, h) per side in training and at test time, so the heatmap can reach
  arm ends that the box cuts off.
- Training: SGD (momentum 0.9, weight decay 1e-4), AMP, batch 4. Augmentation: h/v flips, rotation by up to
  180 degrees (p 0.7), scale jitter exp(+-0.15), brightness/contrast/colour gain, and "photo2" (contrast, gamma,
  grey, blur, noise).
- Frozen weights: a uniform weight average ("model soup") of three runs that share an initialisation:
  - e10: 32 epochs from COCO/ImageNet, lr 0.005, warmup 1000.
  - e12: 16-epoch fine-tune of e10 with a fresh cosine schedule, peak lr 0.002, warmup 300.
  - e13: e12's schedule plus zoom-out augmentation (p 0.15, scale 0.4 to 0.85).

  The soup is one network, so inference costs the same as a single model.
- Inference (all inside `Predictor.predict`):
  1. Four flip views (identity, h, v, hv); the network runs in chunks of up to 8 crops.
  2. Joint Viterbi decoding of each arm's 12 heatmaps over the top 6 peaks per keypoint, with smoothness weight
     beta 3.
  3. The views are mapped back and fused: two detections are the same arm when they are within 6 px, and the
     fused score is the mean over views.
  4. Score threshold 0.825, then polyline NMS at 8 px (symmetric mean nearest-neighbour distance).
  5. Polyline voting: each kept arm becomes the score-weighted mean of its near-duplicates within 9 px whose
     score is at least 0.6 x its own.

Every choice was made on val. The test split was never used.

## Files

| file | content |
|---|---|
| `predictor.py` | common-interface `Predictor(device, **config)`; `predict(list of uint8 512x512 RGB)` returns, per crop, a list of 12 x 2 float32 polylines (base to tip) |
| `common.py` | model builder, TTA and fusion, Viterbi keypoint decoder, post-processing (verbatim copy of `../code/common.py`) |
| `config.json` | frozen settings; `ckpt` is an absolute path on the pod; `mem_frac` null (no GPU memory cap) |
| `weights/s_e10e12e13.pt` | soup checkpoint (468 MiB, sha256 `8485088e445fcd440f0d5fb25b0004d2d5b645aa8bd156232c3eef5ec18cae81`); also on pose-a in `/workspace/pb/methods/keypoint_rcnn/final/weights/` |
| `setup_env.sh` | recreates `/workspace/pb/methods/keypoint_rcnn/venv` (uv, CPython 3.11.11, torch 2.7.1+cu128, torchvision 0.22.1+cu128, pinned) |
| `val_check.sh` | the freeze check: run_predictor.py on val at batch 4 and 8, then score.py |
| `val_preds_b{4,8}.json`, `val_metrics_b{4,8}.json` | outputs of that check |
| `prelim_bench.sh`, `prelim_timing.json`, `prelim_timing_gpu*.txt/log` | preliminary timing on pose-a |

Usage on a pod (from `/workspace/pb`):

    bash methods/keypoint_rcnn/final/setup_env.sh
    methods/keypoint_rcnn/venv/bin/python harness/run_predictor.py --predictor methods/keypoint_rcnn/final/predictor.py \
      --config methods/keypoint_rcnn/final/config.json --labels data/val.jsonl --out preds.json
    methods/keypoint_rcnn/venv/bin/python harness/score.py --pred preds.json --split val

On pose-a the system `python3` has no scipy, which `score.py` imports. Score with the method venv instead; it is
the same script and gives the same numbers.

## Best experiment: `soup3_tta4_vote_t825`

Validation (478 crops, 4,801 arms), harness/score.py:

| run | precision | recall | F1 | group-macro F1 | F1 3-7 | F1 8-12 | F1 13+ | median Chamfer |
|---|---|---|---|---|---|---|---|---|
| best.json (round 9, `code/predictor.py`, batch 4) | 0.862 | 0.777 | **0.8174** | 0.758 | 0.721 | 0.791 | 0.902 | 2.66 px |
| this frozen predictor, batch 4 | 0.862 | 0.777 | 0.8171 | 0.758 | 0.720 | 0.791 | 0.902 | 2.66 px |
| this frozen predictor, batch 8 | 0.862 | 0.777 | 0.8173 | 0.758 | 0.720 | 0.791 | 0.902 | 2.65 px |
| our pipeline (target) | 0.820 | 0.784 | 0.801 | 0.751 | 0.692 | 0.762 | 0.908 | 2.73 px |

The frozen predictor reproduces best.json to within 0.0003 F1. At batch 4 it finds 3,729 true positives
against 3,730 before, and every crop has the same number of predicted arms as in `../best_val_preds.json`. The
median keypoint difference between the two runs is 0.07 px. The small differences come from GPU arithmetic that is not
bit-reproducible under AMP (float16, cuDNN algorithm choice), which moves scores and keypoints in the last
digits and flips the occasional arm near the score or 8 px limits. At batch 8 the crops are also grouped
differently in each forward pass. The
earlier campaign saw about +-0.002 F1 from such noise between settings.

Compared with our pipeline, this baseline is higher on precision, pooled F1, group-macro F1, the 3-7 and 8-12
arm groups and median Chamfer. It is lower on recall (0.777 vs 0.784) and on 13+ arms (0.902 vs 0.908).
Selection caveat: soups of other members scored 0.813 to 0.818. That spread is about as large as soup3's lead
over its best single member (e10: 0.8129), so part of the margin may come from choosing soup3 on val. The
simplest equivalent fallback is `../configs/e10_tta4_vote.json` (one training run, F1 0.8129, group-macro F1
0.750).

## Base version (paper readout, 2026-11-19)

The paper reports base performance only: one trained model's own weights, run once per crop. The frozen version
above is not a base version (a soup of three runs, and 4 flip views), so the base version is separate:

- Model: **e15** alone (`weights_base/e15_last.pt`, 468 MiB, sha256
  `8e2b327db69640e309ef15d94e0bffa33225377fe6861f0b2c0511e4a95bb536`; on pose-a in
  `/workspace/pb/methods/keypoint_rcnn/final/weights_base/`). It is one training lineage: e10 (32 epochs from
  COCO/ImageNet), fine-tuned 16 epochs as e13 (zoom-out p 0.15), then fine-tuned 6 epochs as e15 with K = 16
  keypoints per arm (new 16-keypoint predictor, lr 0.002, zoom-out p 0.15). No weight averaging.
- Inference: the network once per crop (`tta_views` 1, no flips), AMP (float16 autocast on CUDA, `amp` true),
  Viterbi keypoint decoding (beta 3, top 6 peaks), score threshold 0.875, polyline NMS 8 px, polyline voting
  9 px with floor 0.6 (single-pass duplicate merging). Output: per crop a list of 16 x 2 polylines, base to tip.
- `config_base.json` is read by the frozen `predictor.py`; no separate predictor is needed.
- Selection on val (`sweep_base.py`, `sweep_base.sh`, results in `base_sweep/`): every finished single model
  (e09, e10, e12, e13, e14, e15, e16, e17) was run once over val and its single-pass thresholds were grid-searched
  (score_thr 0.7 to 0.9 x poly_nms 7/8/9 x voting off/on) with the scorer's matching rule. Best single-pass F1 per
  model: e09 0.792, e10 0.800, e12 0.804, e13 0.801, e14 0.799, **e15 0.806**, e16 0.804, e17 0.795. The leading
  models are within about 0.002 F1, which is the size of the GPU-noise spread seen earlier, so the choice
  among e12, e15 and e16 is not meaningful beyond that.

Validation (478 crops, 4,801 arms), `harness/run_predictor.py --batch 4` + `harness/score.py`
(`val_preds_base.json`, `val_metrics_base.json`):

| version | precision | recall | F1 | group-macro F1 | F1 3-7 | F1 8-12 | F1 13+ | median Chamfer |
|---|---|---|---|---|---|---|---|---|
| **base (e15, single pass)** | 0.851 | 0.765 | **0.806** | 0.750 | 0.706 | 0.777 | 0.895 | 2.69 px |
| frozen (soup3, 4 flip views), for reference only | 0.862 | 0.777 | 0.817 | 0.758 | 0.720 | 0.791 | 0.902 | 2.66 px |
| our pipeline (target) | 0.820 | 0.784 | 0.801 | 0.751 | 0.692 | 0.762 | 0.908 | 2.73 px |

Precision mode: fp16 mixed precision (torch.autocast on CUDA). Arm count exact on 31 % of crops, mean absolute
error 1.66 arms. Val prediction time at batch 4 on pose-a: 19.5 s for 478 crops (shared pod CPU; not the final
timing).

Label-free test predictions: `test_preds_base.json` (553 test_public crops, every uid, batch 4, 22.9 s), not
scored. Earlier readout files `config_single.json`, `val_*_single.json` and `test_preds_single.json` are the soup
network run once per crop; they are not a base version (weight average of three runs) and are superseded by this
section.

## Effort

- 63 experiment entries in `../results.jsonl`: 19 training runs (smoke, e01 to e17, and e03 twice), plus
  post-processing, test-time view, ensemble and soup readouts. Failures and aborted runs are included.
- GPU hours: 52.3 h of training logged in results.jsonl. This is wall-clock time on a shared RTX A5000 (pose-a,
  shared with yolo_pose; ~7.6-core CPU quota), so it overstates the GPU work. With candidate dumps, sweeps and
  end-to-end inference, the total is roughly 60 h.

## Preliminary timing (pose-a, RTX A5000)

`prelim_timing.json` (run_predictor.py --bench, all 478 val crops per batch size, `mem_frac` null):

| batch | crops/s | latency at batch 1 |
|---|---|---|
| 1 | 5.00 | p50 195 ms, p90 220 ms |
| 8 | 6.21 | |
| 32 | 6.26 | |

No other process was on the GPU before or after the run (nvidia-smi compute apps were empty). Peak memory was 3.9
GB and mean GPU utilisation 67 %. The pod's CPU is shared: a 7.65-core quota and a host load average of 15 to 23.
The view fusion, NMS and voting run on the CPU, so part of the time is CPU-bound, and a pod with a free CPU may
be faster. Each crop runs 4 network forward passes (the flip views).

## Known failure modes

These come from error analyses of the single models (e02, e09, e10) during development and from the
score.py breakdown of the frozen soup.

- Localisation rather than detection: most errors are near misses at 8-16 px Chamfer. Some arms come out
  parallel-offset along their whole length. Some tips are truncated when the box cuts the arm (keypoint-RoI
  expansion reduces this). The base is placed sideways in the crowded central disk, where adjacent arm bases
  meet.
- Near-duplicate competition: after fusion, 93 % of annotated arms have a candidate within 8 px. Many misses are
  correct candidates that NMS dropped in favour of a slightly worse duplicate. Polyline voting recovers part of
  this, not all.
- Short arms (< 40 px) are mostly missed, and recall rises with arm length.
- Many-armed stars (13+): recall 0.853. Adjacent arms in a dense fan get merged or skipped, which is the gap to
  our pipeline in that group.
- Small, blurry stars: whole-tank frames where the annotated star is small (< 150 px across) and at the frame
  edge, and blurry grey side views against the tank glass. These have low F1, and the model predicts 8-11 arms
  for 5-7 annotated ones. Zoom-out augmentation did not fix this.
- Neighbouring stars: about a third of e02's false positives were more than 16 px from any annotated arm.
  Most were arms of neighbouring, unannotated stars or background. Centre-based filters did not help after voting.
- Arm count: exact on 33 % of crops, mean absolute error 1.6 arms.
- Arm order is arbitrary. Each polyline runs base to tip, but there is no identity or count constraint between
  arms.
