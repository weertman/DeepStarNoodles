# DeepLabCut 3 baseline, frozen 2026-11-19

## Method

DeepLabCut 3.0.2 with its PyTorch engine, used as a multi-animal bottom-up pose estimator. Each arm of the central
star is one DLC "individual" made of K = 8 bodyparts, p0 at the arm base to p7 at the tip, placed at equal arc
length along the annotated arm (`arms_raw`). Up to 28 individuals per image, identity off.

The model is DLC's DEKR model (`net_type: dekr_w32`): an HRNet-W32 backbone (ImageNet weights from DLC/timm) and
a DEKR head. For every arm, the head predicts a centre heatmap and, at each grid cell (stride 4), the offsets from
the centre to the 8 keypoints, plus one heatmap per keypoint. At inference each centre peak gives one 8-point arm.

Changes from DLC's defaults, all chosen on val:
- Training targets: `pos_dist_thresh` 9 (radius of the keypoint and centre target discs, DLC default 17), and the
  arm centre placed at the arc midpoint (mean of p3 and p4) instead of DLC's mean of all keypoints, which for a
  curled arm can lie off the arm (training-target patch `DLC_CENTER=mid` in `code/fast_targets.py`; inference uses
  DLC unchanged).
- Training: 40 epochs, batch 8, AdamW lr 5e-4, 1e-4 from epoch 28, 1e-5 from 36; rotation +-180 deg, scale
  0.75-1.25, motion blur, Gaussian noise; bf16 autocast. Trained on the 4,062 train crops only.
- Decoding: pose NMS off, combined keypoint scores, no heatmap snapping, centre-peak max-pool 3 x 3 (DLC hard-codes
  5 x 5, which merges neighbouring arm centres).
- Post-processing: keep keypoints with score >= 0.05; keep arms with >= 6 kept keypoints and mean keypoint score
  >= 0.1; join base -> tip; Chaikin smoothing twice. No duplicate removal.

## Files

| file | what |
|---|---|
| `predictor.py` | harness interface: `Predictor(device, **config)`, `predict(list of 512x512 uint8 RGB)`; DLC's inference runner batches internally (`batch_size` 32) |
| `config.json` | paths on the pod (`/workspace/pb/methods/dlc/final/weights/...`); relative paths resolve against this folder |
| `weights/snapshot-040.pt` | 119 MB, sha256 `d0a06d41eb10f5b2bdd8a28431ff30561288a36677c0d38d1e8253d9c11aa0af` (copy of `runs/projK8/.../armsNov18-trainset89shuffle19/train/snapshot-040.pt`) |
| `weights/pytorch_config.yaml` | DLC model config of that run (shuffle 19); `learning_stats.csv` training losses |
| `setup_env.sh`, `requirements.lock.txt` | recreate the venv (Python 3.11.11, deeplabcut 3.0.2, torch 2.7.1+cu128) |
| `val_preds.json`, `val_metrics.json` | verification run below |
| `prelim_timing.json`, `bench_run.log`, `gpu_during_bench.log` | preliminary timing |

Run on a pod:

    bash /workspace/pb/methods/dlc/final/setup_env.sh          # creates /workspace/pb/methods/dlc/venv
    cd /workspace/pb && methods/dlc/venv/bin/python harness/run_predictor.py --predictor methods/dlc/final/predictor.py \
        --config methods/dlc/final/config.json --labels data/val.jsonl --out preds.json

Use the venv's python for `run_predictor.py` (it imports DeepLabCut). The pod's system python3 lacks scipy, so we
also ran `score.py` with the venv's python.

## Best experiment and validation result

`r5_dekr_w32_t9_cmid_e040_pool3`: the final epoch of the arc-midpoint-centre DEKR run, with the post-processing
above.

| precision | recall | F1 | group-macro F1 | F1, 3-7 arms | F1, 8-12 arms | F1, 13+ arms | median Chamfer |
|---|---|---|---|---|---|---|---|
| 0.887 | 0.717 | 0.7929 | 0.7164 | 0.676 | 0.755 | 0.893 | 2.63 px |

DeepStarNoodles on the same crops: 0.820 / 0.784 / 0.801 / 0.751 (3-7: 0.692, 8-12: 0.762, 13+: 0.908, 2.73 px).

Verification (2026-11-19, pose-c): this `predictor.py` + `config.json` through `harness/run_predictor.py`
(default `--batch 8`) and `harness/score.py` gives F1 0.7929 and group-macro F1 0.7164, exactly best.json, and the
predictions are byte-identical to the development predictor's. Byte-identical predictions also came from a venv
newly built by `setup_env.sh` with the Hugging Face hub offline and an empty cache. The batch size changes the
results only by floating-point noise: `--batch 32` gives F1 0.7931 (gmF1 0.7168) and `--batch 1` 0.7930 (0.7167).

Preliminary timing (`prelim_timing.json`, A40 on pose-c, 478 val crops): batch 1: 10.4 crops/s (p50 99 ms,
p90 113 ms); batch 8: 38.3 crops/s; batch 32: 41.8 crops/s. No other process was on the GPU during the
measurement (the GPU log shows only this process's 3.8 GB; the armseg agent had nothing running), but the pod's
CPU is limited to 7.65 cores and shared, and DLC's per-image preprocessing and DEKR decoding run partly on the
CPU, so throughput at large batches is probably CPU-bound.

## Effort

- 134 rows in `../results.jsonl` (rounds 1-7, the stopped run below and the freeze check), covering about 30 training runs: ResNet-50
  bottom-up + PAF assembly, fine-tuning at larger input sizes, HRNet-W32 + PAF, DEKR W32 / W48, target radii,
  offset loss weights, augmentation (hflip, covering, hist_eq), longer schedules, an arc-midpoint centre, a wider
  offset head, and DLC's BUCTD/CTD refiner (`ctd_prenet_rtmpose_m`). Prediction-time changes were also tested:
  flip and dihedral TTA, input rescaling, heatmap refinement, cell fusion, ensembles.
- Total GPU time: about 58 GPU hours on the shared A40 (training-log durations summed over runs, 55 h, plus
  evaluation). Several runs often shared the GPU at the same time, so this sums wall-clock run time, not exclusive
  GPU time. `train_gpu_hours` in results.jsonl is cumulative per snapshot and must not be summed.
- Not finished: `r6_dekr_w32_t9_cmid_off30d2` (cmid + wider dilated offset head) was stopped at epoch 23/40 for the
  freeze; at e004-e020 it was within noise of cmid (-0.002 to +0.014 F1).

## Known failure modes

- Missed arms dominate (recall 0.717 vs precision 0.887). For 16% of annotated arms the nearest raw DEKR pose is
  8-16 px off and for 6.5% more than 16 px off: the arm base lands in the right place but the regressed tip drifts
  15-25 px. The cause is offset regression, so it cannot be fixed by thresholds, snapping or refinement; the
  BUCTD refiner only copied its input arms.
- Small stars with many short, curled or overlapping arms (the 3-7 group are mostly small starseg juveniles):
  neighbouring arm centres merge, F1 0.676.
- Tiny stars in letterboxed tank views, stars against tank walls, and blurry upscaled grey night/IR crops carry
  most of the false positives; upscaling the input did not help. Neighbouring stars are not the main source
  (an earlier failure look found 18 of 256 false positives in the 3-7 group on crops with ignore polygons).
- Overlapping arms: about 3% of annotated arms are lost because one predicted arm covers two overlapping arms.

## Final readout (2026-11-19, pose-c)

- Single-pass variant: the frozen predictor already evaluates one network once per crop (no TTA, no ensemble, no
  multi-scale), so `config_single.json` is a copy of `config.json` (same thresholds). Val through
  `run_predictor.py --batch 8` + `score.py`: P 0.8871 / R 0.7167 / F1 0.7929 / gmF1 0.7164 (`val_metrics_single.json`);
  `val_preds_single.json` is byte-identical to `val_preds.json`.
- Test predictions without labels: `test_preds.json` (config.json) and `test_preds_single.json` (config_single.json),
  all 553 uids of `test_public/crops.jsonl`, `--batch 8`, byte-identical to each other; 4,735 predicted arms.
  Not scored (no test labels opened).

## Base version (reported in the paper)

The paper reports base performance only: one trained model's own weights, evaluated once per crop, with the
method's normal single-pass post-processing and thresholds chosen on val. The frozen version already is this, and
it is also the best single model by single-pass val F1 among all DLC runs (next best single model: cmid e036, F1
0.7886; the only entries at or above 0.79 besides it were 2-model ensembles or the BUCTD two-stage refiner, which
are excluded). So `config_base.json` = `config.json` (weights `weights/snapshot-040.pt`, no `weights_base/` needed).

- What it is: DEKR HRNet-W32 snapshot-040 (cmid run), one forward pass per crop, no TTA/ensemble/soup/multi-scale;
  centre-peak 3x3 max-pool, keypoints score >= 0.05, arms with >= 6 keypoints and mean score >= 0.1, Chaikin x2.
- Precision: fp32 (DLC's inference runner, no autocast; bf16 autocast was used in training only).
- Val (`run_predictor.py --batch 8` + `score.py`, pose-c, 2026-11-19): P 0.8871 / R 0.7167 / F1 0.7929 /
  gmF1 0.7164; F1 3-7 0.676, 8-12 0.755, 13+ 0.893; median Chamfer 2.63 px (`val_metrics_base.json`).
  `val_preds_base.json` is byte-identical to `val_preds.json`.
- Test: `test_preds_base.json`, all 553 test_public uids, 4,735 arms, byte-identical to `test_preds.json`. Not scored.
