# Classical baseline (frozen): c38_px29_tipbase_bag5

No neural networks and no GPU. Image filters, gradient-boosted decision trees (scikit-learn
HistGradientBoosting), skeletons, ridge tracking and shortest paths, all on the CPU.

## The method in plain words

1. **Pixel features.** Every pixel gets a hand-made filter bank (ilastik style, 78 features): colour in normalised
   Lab, Gaussian smoothings, gradient magnitude, Hessian eigenvalues and Laplacian of Gaussian at 10 scales
   (sigma 1-24 px), how well the local ridge direction points away from the crop centre, and the distance from
   the crop centre.
2. **Pixel classifier with auto-context (4 stages).** A gradient-boosted tree model labels each pixel (every 2nd
   pixel, then bilinear upsampling) as arm centreline (within 2 px of an annotated arm), disc or background.
   Each later stage sees the filter bank plus features computed from the previous stage's maps (smoothed maps,
   their Hessian, positions relative to the estimated disc centre). Stages are trained on disjoint training
   crops so a stage never sees maps of crops its predecessor was fitted on. Stage 3 adds sibling regressors on
   the same features: distance to the nearest arm centreline, an instance-separation score (low in the gap
   between two touching arms), and proximity to an arm tip and to an arm base. Stage 4 uses the stage-3 class,
   distance and separation maps as context and predicts all three again.
   Training labels come from `arms_raw`; pixels inside `ignore` polygons are left out of training.
3. **Arm-centre map.** g3 = cbrt(p_centreline x (1 - d/12) x s), with d the regressed distance and s the
   separation score; a second map sqrt(p_centreline x (1 - d/12)) adds candidates.
4. **Candidate arms.** From the disc found in the disc map: radial ridge tracking outwards from each angular peak
   around the disc (5 length variants per seed), skeleton-graph paths of the thresholded map (thresholds
   0.3-0.6), and geodesic minimal paths from the disc centre.
5. **Arm selection.** A 5x bagged gradient-boosted classifier scores each candidate from 44 hand-made trace
   features (map values along the trace, ridge contrast, length, curvature, disc geometry, and 11 features from
   the tip and base proximity maps). Candidates above 0.35 are accepted in score order unless more than 30% of
   them lies within 3 px of an arm already accepted.
6. Output: one polyline per accepted arm, base (disc) to tip, in 512-px crop coordinates.

## Best experiment and settings

`c38_px29_tipbase_bag5` (round 6 of the hill climb). Settings are in `config.json`:
stage-4 models `px29/model_{cls,dist,sep}.pkl` (stage-3 chain px15 + px24 + px28 + px33 tip/base, stage 2 px14,
stage 1 px12, linked through `weights/px29/stage3_cfg.json` and the `stage1` entry inside each pickle),
`comb g3`, secondary map `gmean`, stride 2, trace classifier `r6/trace_clf_tb_bag5.pkl`, `clf_thr 0.35`,
`nms_frac 0.3`, `nms_r 3`, `tb_feats true`.

Training data: train split only (4,062 crops, split into disjoint sets for the stages). Every choice was made on val.

## Validation metrics (478 val crops, official `harness/score.py`)

| precision | recall | F1 | group-macro F1 | F1 3-7 arms | F1 8-12 arms | F1 13+ arms | median Chamfer |
|---|---|---|---|---|---|---|---|
| 0.692 | 0.474 | 0.563 | 0.480 | 0.458 | 0.529 | 0.657 | 4.09 px |

DeepStarNoodles on the same crops: P 0.820, R 0.784, F1 0.801, group-macro F1 0.751.

Reproduced by this frozen predictor through `harness/run_predictor.py` (see `verify/`): F1 0.5627, P 0.6922,
R 0.4741, group-macro F1 0.4801, the same as best.json; the polylines are identical to the development
end-to-end run (`runs/r6/e2e_c38_val.json`) in 478 of 478 crops. A 16-crop check on pod pose-c gave the same
polylines as the local machine.

## Effort

- Experiments: 39 scored pipeline configurations in `../results.jsonl` (41 lines; `c31_e2e` and `c38_final` are
  end-to-end re-runs of c31 and c38), from F1 0.279 (c01) to 0.563 (c38), over 6 hill-climb rounds; besides these, about 38 local
  tuning grids (thresholds, NMS, decoder variants) logged in `../LEDGER.md` without a results line, and 31 pixel
  model trainings (px01-px33; px13 was never made and px32 was stopped unfinished).
- GPU hours: **0** (CPU only, at most 16 cores of the shared lab machine).

## Speed

| where | CPUs used | batch 1 | batch 8 | batch 16 | batch 32 | latency at batch 1 (p50 / p90) |
|---|---|---|---|---|---|---|
| lab machine, all 478 val crops | 16 (taskset 0-15), load average 20-28 from other jobs | | | 0.49 crops/s | | |
| pod pose-c, preliminary, first 64 val crops | 7 (container quota 7.65 CPUs) | 0.11 crops/s | 0.12 | | 0.14 | 8.6 s / 10.2 s |

The pod run (`prelim_timing.json`, `--bench --batch-sizes 1,8,32 --bench-crops 64`) shared the pod with the
dlc and armseg jobs: the A40 was at 100% utilisation with 12-38 GB in use by them, and the pod's load average was
9-19 on its 7.65-CPU quota, so the CPU-bound pipeline competed for cores and these numbers are a lower bound.
Its "gpu" field reads "cpu" because the venv has no torch and nothing runs on the GPU.

Batching: a batch of n > 1 images is spread over `workers` single-thread processes (one image per process); a
batch of 1 runs in the main process with `threads` threads (only the tree models are multi-threaded there).
`workers` and `threads` default to `auto` = min(16, CPU affinity, container CPU quota). The GPU is not used and
`device` is ignored, so the timing depends only on the CPU cores the container gets.

## Known failure modes

- **Misplaced disc centre** (about a quarter of val crops, error > 30 px): side views and fan-shaped views
  where the arm bases lie on an arc at one edge of the disc, and crops where the disc of a neighbouring star is
  picked. Recall there is 0.14 and precision 0.29, because the candidates are rooted at the wrong disc. The
  error is a bias of the disc map, not noise (flip test-time augmentation and model averaging do not change it).
- **Touching or overlapping arms** merge into one ridge; one of them is missed, or a trace jumps between them.
- **Tips in the wrong place**: in crops with a good disc, half the false positives are near misses (Chamfer
  8-12 px), mostly arms stopped short of or run past the tip.
- **Wide arms** give broad, flat ridges in the centreline map, and short or partly hidden arms give weak ones;
  both are missed more often (F1 0.46 in 3-7 arm crops against 0.66 in 13+ arm crops).
- Slow: CPU only, several CPU-seconds per crop (about 47 CPU-s per crop on the lab machine).

On maps drawn from the ground truth the same decomposition reaches F1 0.91, so the limits are the pixel maps
and the arm selection, not the polyline extraction.

## Files

- `predictor.py`: harness interface (`Predictor(device, weights_dir="weights", **config)`, `predict(images)`).
- `code/`: frozen copy of the method code used at inference (`methods/classical/code` at the freeze; the only
  change is that model paths resolve inside `weights/`).
- `config.json`: the c38 settings; model paths are relative to `weights/` (on the pod
  `/workspace/pb/methods/classical/final/weights`).
- `weights/`: the 11 pickled tree models and the stage-3 link file (33 MB). They need scikit-learn 1.9.1.
- `requirements.txt`, `setup_env.sh`: pinned environment (Python 3.12.3 via uv, numpy 2.5.5, scipy 1.18.1,
  scikit-learn 1.9.1, scikit-image 0.26.0, opencv-python-headless 5.1.0.95, pillow 13.0.0).
- `verify/`: val predictions and metrics of the frozen predictor; `prelim_timing.json`: preliminary benchmark.

Run (pod):

    bash /workspace/pb/methods/classical/final/setup_env.sh
    cd /workspace/pb && methods/classical/venv/bin/python harness/run_predictor.py \
        --predictor methods/classical/final/predictor.py --config methods/classical/final/config.json \
        --labels data/val.jsonl --out preds.json --device cpu --batch 16

## Single-pass variant (final readout, 2026-11-19)

`config_single.json`: the same predictor with one trace classifier (member 0 of the 5x bag, seed 100,
`weights/r6/trace_clf_tb_m0.pkl`) instead of the bag mean; thr 0.35 and NMS 0.3 as frozen (best for that model on val).
Val: P 0.679, R 0.469, F1 0.555, group-macro F1 0.475 (`val_metrics_single.json`). Test predictions without labels:
`test_preds.json` (frozen config) and `test_preds_single.json`; val predictions `val_preds.json`, `val_preds_single.json`.

## Base version (report this one)

The paper reports only base performance: one trained model's own weights, one pass per crop, no TTA, no ensembles
or unions of models, no weight averaging, no multi-scale. The frozen c38 is not a base version only because its
trace classifier is a mean of 5 bagged models; the pixel cascade is one chain of models evaluated once per crop.

`config_base.json` (same `predictor.py` and pixel models as `config.json`): the trace classifier is a single
HistGradientBoosting model, member 4 (seed 104) of the round-6 c39 bag (`runs/r6/trace_clf_tbc_bag5.pkl`),
extracted unchanged into `weights_base/r6/trace_clf_tbc_m4.pkl` (its stored config adds the disc-free tip -> base
candidate paths, `tb_cands 1`, to the pool). Thresholds clf_thr 0.35, NMS overlap 0.2, radius 3 px.
Selection on val: each of the 10 single members of the c38 and c39 bags scored alone on the cached val dumps over
thr 0.20-0.50 x NMS 0.2/0.25/0.3 (`code/base_select.py`, `base_select/grid_{tb,tbc}.json`); best per member
0.5560-0.5628, this one the best (best c38 member: m3, 0.5612). The differences are inside the trace-classifier noise
(+-0.005), and picking the best of 210 grid points on val makes the val number slightly optimistic.

Val (478 crops, `harness/run_predictor.py` + `harness/score.py`, `val_metrics_base.json`), precision mode fp64/fp32
on the CPU (scikit-learn / numpy; no GPU, no fp16):

| precision | recall | F1 | group-macro F1 | F1 3-7 arms | F1 8-12 arms | F1 13+ arms | median Chamfer |
|---|---|---|---|---|---|---|---|
| 0.702 | 0.470 | 0.563 | 0.488 | 0.459 | 0.533 | 0.652 | 4.07 px |

Files: `val_preds_base.json`, `test_preds_base.json` (553 label-free test crops, not scored), script
`run_base.sh` (local cores 24-39, batch 16), log `base_readout.log`. `config_base.json` and the member pickle are on
pose-c under `/workspace/pb/methods/classical/final/` (md5 checked). `config.json` and `weights/` are unchanged.
