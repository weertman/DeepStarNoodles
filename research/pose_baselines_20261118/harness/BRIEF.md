# Baseline campaign brief (read this every round)

## Purpose

DeepStarNoodles traces every arm of a sunflower sea star (*Pycnopodia helianthoides*) in a 512 x 512 crop as a
polyline from base to tip (dense field network + recurrent tracer). The paper's weakest point is that it has no
comparison to existing pose-estimation approaches. Each agent in this campaign builds the **strongest honest
version of one existing method** for the same task, hill-climbing on the validation split. Later the frozen
version of every method is scored once on the locked test split and timed on one common GPU, next to ours.

Try to beat our numbers. A weak baseline is worthless to the paper and to reviewers; a strong one is the point.

Our published pipeline on the validation crops (target to beat):

| precision | recall | F1 | group-macro F1 | F1, 3-7 arms | F1, 8-12 arms | F1, 13+ arms | median Chamfer |
|---|---|---|---|---|---|---|---|
| 0.820 | 0.784 | 0.801 | 0.751 | 0.692 | 0.762 | 0.908 | 2.73 px |

## Data (identical for every method)

Local base `B=$CAMPAIGN`; on every pod `/workspace/pb`
holds `data/`, `harness/`, `core_snapshot/`, `external/` (same layout).

- `data/images/{train,val}/<uid>.png`: 512 x 512 RGB crops (each dataset image resized to 512 x 512, aspect not kept).
- `data/train.jsonl` (4,062 crops), `data/val.jsonl` (478 crops). One JSON per line:
  - `uid`, `image` (relative to `data/`), `orig_size`, `split_group_id`, `source_family`
  - `arms_raw`: annotated arm polylines, 512-px coordinates, **base -> tip** (use for training labels)
  - `arms_gt`: the same arms Chaikin-smoothed and resampled every 1 px (what the scorer matches against)
  - `landmarks`: `mouth`, `madreporite`, `butthole` points (512 px)
  - `ignore`: polygons over neighbouring stars whose arms are NOT annotated (329 crops have them).
    Crops often contain parts of other stars; only the central animal is annotated.
- Arms per crop: 3 to 28. Every arm of the central star is annotated, including short and partly hidden ones.

## Scoring (the paper's exact rule)

Predictions: JSON `{"<uid>": [[[x, y], ...], ...]}`, one list of polylines per crop, 512-px coordinates, every
val uid present. Score on the pod (system python3) or locally:

    cd /workspace/pb && python3 harness/score.py --pred <preds.json> --split val --out <metrics.json>

A predicted and an annotated arm match when their symmetric mean nearest-neighbour Chamfer distance is at most
8 px; predictions are resampled every 2 px; pairs are taken closest first, one to one. Report precision,
recall, F1 (pooled), group-macro F1, F1 by arm count, median Chamfer.

## Common predictor interface (required at freeze, recommended from the start)

`harness/run_predictor.py` drives any method through a file `predictor.py` with
`class Predictor: __init__(self, device, **config)` and `predict(self, images: list[np.ndarray]) -> list[list[np.ndarray]]`
(uint8 RGB 512 x 512 in; per image a list of N x 2 polylines out). Everything after image decoding (preprocessing,
network, post-processing) happens inside `predict`, because the final timing measures exactly that.

    python3 harness/run_predictor.py --predictor <predictor.py> --config <cfg.json> --labels data/val.jsonl --out preds.json
    python3 harness/run_predictor.py ... --bench --batch-sizes 1,8,32 --bench-out timing.json

## Pods

`$B/harness/pod <slot> '<command>'` runs a command; `--put <local> <remote>` and `--get <remote> <local>` copy
with rsync. `$B/harness/pod list` shows the pods. Use `tmux` on the pod for anything longer than a few minutes,
log to a file, and poll with short commands (`tail -3 log`, `nvidia-smi --query-gpu=memory.used --format=csv`).
A single Bash call may last at most 10 minutes; to wait, `sleep 540` then check, and keep printed output short.

- pose-a: RTX A5000 24 GB, shared by `yolo_pose` and `keypoint_rcnn`: keep your jobs under 11 GB, check
  `nvidia-smi` before launching.
- pose-b: RTX A5000 24 GB, `sleap` alone.
- pose-c: A40 46 GB, shared by `dlc` and `armseg`: keep your jobs under 22 GB.
- `classical` runs on the local CPU: use at most 16 threads (`taskset -c 0-15`, `OMP_NUM_THREADS=16`); the machine is shared.

Install your tool in its own environment on the pod, `/workspace/pb/methods/<key>/venv` (python -m venv or uv;
`pip install uv` is fine). Do not break the pod's system python (the scorer uses it). Pin versions you use.

## Rules (fairness and integrity)

1. Train only on `train`; choose everything (architecture, K, thresholds, epochs, post-processing) on `val`.
2. The test split is not on the pods. Never open anything under `$B/test_locked/` or `$B/anchor/`.
3. Input is the 512 x 512 crop only, the same input our pipeline gets. No outputs, weights or maps of our models
   (Hydra, tracer, StarSeg) may be used. ImageNet/COCO-pretrained backbones from the tool are fine.
4. Use the tool's standard model families; adaptations of the *task encoding* are expected (for example each arm
   as one instance with K keypoints along it, base to tip) and so are hyperparameters, augmentation, resolution,
   training length, thresholds and post-processing (keypoint filtering, curve fitting, removal of duplicates).
   Using `ignore` polygons to mask neighbouring stars from the training loss or images is allowed in training only.
5. Log every experiment, including failures, in your ledger. No silent selection.
6. Never create, stop or terminate pods, and never spend money. Never use the local GPUs.
7. Do not modify anything outside `$B/methods/<key>/` locally or `/workspace/pb/methods/<key>/` on the pod
   (the harness, data and other methods' folders are read-only for you).

## Your state (survives between rounds; each round starts with a fresh agent)

- `$B/methods/<key>/LEDGER.md`: short, readable log: what you tried, why, val result, decision. Update every round.
- `$B/methods/<key>/results.jsonl`: one line per experiment:
  `{"exp_id", "round", "description", "val": {precision, recall, f1, group_macro_f1, f1_by_arm_count, chamfer_median_px}, "train_gpu_hours", "infer_crops_per_s_rough", "notes"}`
- `$B/methods/<key>/code/`: the source of truth for your code; push it to `/workspace/pb/methods/<key>/code/`.
- Large outputs (checkpoints, caches) stay on the pod under `/workspace/pb/methods/<key>/runs/<exp_id>/`.
- `$B/methods/<key>/best.json`: the current best experiment (exp_id, val metrics, how to reproduce it, checkpoint path).
