# SLEAP baseline, frozen (2026-11-19)

Tool: **sleap-nn 0.3.5**, the PyTorch backend of SLEAP (sleap-io 0.9.5, torch 2.15.0+cu132, Python 3.11.11).
Frozen experiment: `td_k8_union@n4best+n5final_merge_ttaci8_tuned` (round 7 of the hill-climb).

## The method in plain words

Each arm is one SLEAP instance, with a skeleton of 8 nodes in a chain from the base (n0) to the tip (n7). The
nodes are placed at equal arc length along each annotated arm (`code/convert.py`). This is SLEAP's standard
**top-down** approach, run twice:

1. **Find one anchor per arm.** A SLEAP *centroid* model (ImageNet ConvNeXt-Tiny encoder with SLEAP's decoder,
   input downscaled to 384 px) predicts a confidence map with one peak per arm, at node n4 (the middle of the arm).
2. **Predict the whole arm from its anchor.** A SLEAP *centered-instance* model (ConvNeXt-Tiny, 256 x 256 crop
   around each anchor) predicts the 8 nodes of the arm that the crop is centred on. The confidence maps are averaged
   over the 8 flips and 90-degree rotations of each crop (test-time augmentation).
3. **Turn instances into polylines.** A node is kept if its peak is >= 0.05. Each arm is the polyline through its
   kept nodes, from base to tip. Instance score = centroid peak x mean node peak. Arms with fewer than 3 nodes or
   a score below 0.07 are dropped. Near-duplicates are removed, highest score first: two arms count as duplicates
   when their symmetric mean nearest-neighbour distance is below 6 px.
4. **A second pipeline anchored at n5** (5/7 of the way to the tip; both models fine-tuned from the n4 ones) runs
   the same steps. Its arms are combined with the n4 arms. Each n4 arm is paired with the closest n5 arm within
   8 px (one to one, closest pairs first), and the paired nodes are averaged with weights peak^2 (n5 counts
   half). Then every n5 arm with a score of at least 0.125 that lies more than 8 px from all kept arms is added.

Everything after image decoding happens in `Predictor.predict()`: SLEAP's own preprocessing, both networks
and all the post-processing. Batching: sleap-nn takes up to `batch_size` (32) images per forward pass, and the
centered-instance crops go through in chunks of `ci_chunk` (24), with 8 TTA passes per chunk.

## Files

| file | what |
|---|---|
| `predictor.py` | harness interface (`Predictor(device, **config)`, `predict(list of 512x512x3 uint8) -> per image list of N x 2 polylines`) |
| `config.json` | frozen settings; model dirs relative to `/workspace/pb` |
| `weights/{n4_centroid,n4_ci,n5_centroid,n5_ci}/` | `best.ckpt` (weights only, 352 MB each, 1.4 GB in all) + `training_config.yaml` |
| `setup_env.sh` | rebuilds the exact venv at `/workspace/pb/methods/sleap/venv` on a fresh RunPod pod, writes `final/env.sh`, runs a smoke test |
| `requirements.txt` | `uv pip freeze` of the original venv (206 pins, installed with `--no-deps`) |
| `syslib_debs/` | Ubuntu 22.04 libEGL/libGL debs needed by skia-python (unpacked locally, not installed system-wide) |
| `export_weights.py` | how `weights/` was made from `snap/` (drops optimizer state; nulls training-only init pointers) |
| `verify_val.sh` | the harness reproduction run on val (`val_check/`) |
| `prelim_timing.json` | preliminary timing on pose-b (see below) |

To run on another pod: copy `harness/`, `data/` and this `final/` folder to `/workspace/pb/...`, then

    bash /workspace/pb/methods/sleap/final/setup_env.sh
    source /workspace/pb/methods/sleap/final/env.sh && cd /workspace/pb
    python harness/run_predictor.py --predictor methods/sleap/final/predictor.py --config methods/sleap/final/config.json \
        --labels data/val.jsonl --bench --batch-sizes 1,4,8,16,32 --bench-out timing.json

torch 2.15.0 exists only as a CUDA 13.2 build. The pod's NVIDIA driver must support CUDA 13 (driver >= 580);
the CUDA version of the base image does not matter. pose-a, pose-b and pose-c all run driver 595.112.07. On an
older driver the script stops; `ALLOW_CU128_FALLBACK=1` installs torch 2.11.0+cu128 instead, which is not the
validated build. I tested the script on pose-b into a scratch venv: its `uv pip freeze` is identical to
`requirements.txt`, and the smoke test passed. The uv cache was warm, so that test did not download anything.
The pod's system python3 has no scipy, so `harness/score.py` was run with the venv python.

## Models (all trained on `train` only; every choice made on `val`)

| model | what | training |
|---|---|---|
| n4 centroid (`snap/r3_c075_final`) | ConvNeXt-T (ImageNet init), anchor n4, input scale 0.75, output stride 2, confmap sigma 1.5 (x stride = 3 px at scale 0.75) | trained at scale 0.5 (`td_cen_k8_cnx_s05_v1`, stopped at epoch 31, best checkpoint epoch 29), then fine-tuned 20 epochs at scale 0.75, lr 5e-5 cosine; last checkpoint (epoch 19) |
| n4 CI (`snap/r4_cicnxft6`) | ConvNeXt-T (ImageNet init), crop 256, anchor n4, output stride 2, sigma 2.5 (x stride = 5 px) | 40 x 1000 steps, batch 6, lr 1e-4 plateau, then a 6 x 1000-step cosine fine-tune (1e-4 -> 1e-6) |
| n5 centroid (`snap/r6_cen5_final`) | same as the n4 centroid, anchor n5 | fine-tuned from the n4 centroid, lr 5e-5 cosine, 8 epochs, batch 4; best.ckpt (the checkpoint records epoch 6, 0-based) |
| n5 CI (`snap/r6_ci5_final`) | same as the n4 CI, anchor n5 | fine-tuned from the n4 CI, 6 x 1000 steps, lr 1e-4 cosine |

Augmentation for all models: rotation +-180 deg, horizontal flip, scale 0.8-1.2, brightness and contrast 0.7-1.3, Gaussian noise.
Training code, configs and scripts: `methods/sleap/code/` (`train.py`, `fastmaps.py`, `cfg/`, `ft_cen075.sh`,
`run_cicnx.sh`, `ft_cicnx.sh`, `ft_n5.sh`; full recipe in `best.json` -> `reproduce`). `fastmaps.py` replaces
sleap-nn's CPU target builders with vectorized versions that give the same targets (max diff 2e-7), only to
speed up training.

## Validation metrics (478 val crops, harness scorer)

Reproduced with the frozen predictor through `harness/run_predictor.py` (batch 8) and `harness/score.py`
(`final/val_check/`). The numbers equal best.json to 4 decimals.

| precision | recall | F1 | group-macro F1 | F1, 3-7 arms | F1, 8-12 arms | F1, 13+ arms | median Chamfer |
|---|---|---|---|---|---|---|---|
| 0.8386 | 0.7598 | **0.7973** | 0.7286 | 0.673 | 0.7728 | 0.8877 | 2.69 px |
| *ours: 0.820* | *0.784* | *0.801* | *0.751* | *0.692* | *0.762* | *0.908* | *2.73 px* |

TP 3648, FP 702, FN 1153. Compared with the round-7 harness run, 4348 of the 4350 predicted arms are the same.
Two arms swap order, and the largest coordinate difference is 0.5 px, from GPU numerics with a different batch
composition (sleap-nn batch 32 here, 2 then).

## Effort

- Experiments: **96** logged in `methods/sleap/results.jsonl` (95 over rounds 1-7, plus one bottom-up run that
  was stopped unfinished at the freeze). Each sweep counts as one experiment, though many sweeps covered dozens
  of post-processing configs.
- GPU: one RTX A5000 (pose-b), usually shared by 2-4 jobs. Pod GPU wall time was about **22 h** over rounds 1-7,
  plus about 4 h from an attempt in round 4 that was interrupted, plus about 0.75 h for this freeze: about
  **26.5 h** in all. The per-experiment `train_gpu_hours` add up to 29.9 h, more than the wall time, because jobs
  shared the GPU.

## What was tried (short)

- **Bottom-up** (confidence maps + PAF grouping; UNet, then ConvNeXt-T): 0.624 for the UNet and 0.696 for
  ConvNeXt-T at epoch 5. In the bottom-up model, arms break into short pieces. Joining the pieces gained +0.0005.
  The ConvNeXt bottom-up model added no arms to the top-down union.
- **Top-down**: a UNet gave 0.665. With the ConvNeXt-T centered-instance model, its cosine fine-tune, TTA x8 and
  tuned thresholds the single n4 pipeline reached 0.7914. The n5 union ("fill") gave 0.7948 and the node-wise
  merge 0.7973.
- These did not help: a ConvNeXt-Small centroid; centroid input scale 0.5 or 1.0, or several scales at once;
  384-px CI crops, or running the CI on larger crops than it was trained on; searching around each anchor at test
  time; anchors pooled from 2-3 centroid models; resolution-degradation augmentation; averaging the outputs of
  the UNet and ConvNeXt CI models; pooling all n4 and n5 arms; a tip-anchored pipeline. Re-running the CI on
  crops recentred on each predicted arm reached 0.7979 offline, but cost 4x the n4 CI, so it was not adopted.

## Known failure modes

- **Low-resolution crops.** 44% of val GT arms come from originals under 300 px that were upscaled to 512. Recall
  there is 0.50 (< 150 px) to 0.71 (150-300 px), against 0.83-0.84 on larger originals. The arms are blurry
  bands a few pixels wide. The centroid places about one anchor per arm, but often more than 10 px off, and the
  CI then fails or follows the wrong arm. Given ground-truth anchors, the n4 CI scores F1 0.941 (n5: 0.934), so
  the loss comes from anchor placement, not from the CI.
- **Near misses** cause most errors: of the FPs, 69% (3-7-arm crops) to 78% (8-12) lie 8-16 px from a GT arm that
  is itself unmatched. One blurry arm predicted slightly off counts as one FP plus one FN. Only 2 of 702 FPs lie
  on neighbouring (unannotated) stars.
- **Short, foreshortened arms and few-arm crops** are recalled worst (F1 0.673 on 3-7 arms, against 0.888 on
  13+). A fan of short arms can get only one or two anchors.
- **The base of the arm** is the least accurate node (median CI error with GT anchors 9.7 px at n0, against 2.7-2.9
  px at n3-n5), because the arms merge into the disc there.
- **Speed.** Two pipelines, each with 8-way CI TTA, run four ConvNeXt-T passes plus 16 CI passes per arm, so the
  method is slow (see the timing below). With CI TTA x4 the merge union could not be measured: the run ran out of
  GPU memory in round 7. The single n4 pipeline is about twice as fast and reaches 0.7914 (harness).

## Preliminary timing (pose-b, RTX A5000)

`final/bench_prelim.sh`: `run_predictor.py --bench --batch-sizes 1,8,32 --bench-crops 160 --bench-out
final/prelim_timing.json`, with OMP_NUM_THREADS=4 on the pod's ~7.6 CPUs. I timed only the first 160 val crops,
because the full 478 take about 23 min per batch size at this speed.

| batch | crops/s | latency p50 / p90 (batch 1) | GPU sharing during the measurement |
|---|---|---|---|
| 1 | 0.46 | 2123 / 3335 ms | **shared**: another process's SLEAP clips run (pid 31505, 5.1 GB, not mine) was on the GPU until ~08:07:30 UTC, i.e. for most of this run |
| 8 | 0.75 | | GPU alone (only this benchmark) |
| 32 | 0.75 | | GPU alone |

The model loads in 8.6 s. During the benchmark the GPU sat at 99-100% utilisation and used up to 11.8 GB at
batch 32 (`prelim_timing_gpu.log`), so the cost is GPU compute. For each crop, two centroid passes run, and for
each arm, 2 x 8 centered-instance passes run on 256-px crops. Each model has 88 M parameters (mostly the SLEAP
decoder at output stride 2), and everything runs in fp32. The batch-1 number is pessimistic because of the
sharing; batches 8 and 32 already saturate the GPU. Speed options that were not adopted (val F1 harness/offline):
the single n4 pipeline with TTA x8 (0.7914, about 2x faster), and CI TTA x4 (not measured for the union; it ran
out of memory in round 7 beside other jobs).

## Readout files (added after the freeze; the frozen version above is unchanged)

- `config_single.json` + `predictor_single.py`: **single-pass variant** for the speed/accuracy table. It is the
  frozen n4 pipeline alone (same weights), with CI TTA off and no n5 pipeline or merge, so each network runs
  once per input. `predictor_single.py` imports `predictor.py` unchanged. min_score 0.075 was chosen on val
  (`readout/sweep_single.py`). Run it with `--predictor methods/sleap/final/predictor_single.py --config
  methods/sleap/final/config_single.json`. Val: P 0.8396, R 0.7426, **F1 0.7881**, gF1 0.7176, Chamfer 2.79 px
  (`val_metrics_single.json`), about 8.7 crops/s on pose-b at batch 8, against about 0.67 for the frozen version.
- `val_preds.json` (frozen config, = `val_check/preds.json`) and `val_preds_single.json`: the scored val predictions.
- `test_preds.json` and `test_preds_single.json`: predictions on the 553 label-free test crops (not scored).

## Base version (reported in the paper)

The paper reports one base version per method: one trained model's own weights, each network evaluated once per
input, with the method's normal single-pass post-processing and thresholds chosen on val. For SLEAP that is
**the single-pass variant above**: `config_base.json` (same settings as `config_single.json`) with
`predictor_single.py`, which imports the frozen `predictor.py` unchanged.

- Model: SLEAP's standard top-down model, i.e. one n4 centroid network (ConvNeXt-T, input scale 0.75) and one n4
  centered-instance network (ConvNeXt-T, 256-px crops), the frozen weights in `weights/n4_centroid` and
  `weights/n4_ci`. The centroid runs once per crop, the CI once per anchor. Top-down SLEAP is a two-stage cascade by
  design; this is not an ensemble. No TTA, no n5 pipeline, no union/merge, no weight averaging, one input scale.
  No `weights_base/` is needed.
- Post-processing (chosen on val, `readout/sweep_single.py`): node peak >= 0.05, instance score = centroid peak x
  mean node peak >= 0.075, >= 3 nodes, near-duplicate removal at 6 px.
- Why this model: it has the best single-pass val F1 of the trained models. The n5 pipeline reaches only 0.7857
  even with CI TTA x8, and the other n4 model pairs scored 0.7803-0.7857 single-pass (results.jsonl, rounds 4-5).
  The n5 pipeline was not re-run single-pass, because the GPU was busy with the common timing benchmark.
- Precision: **fp32** throughout (no autocast).
- Val (harness `run_predictor.py` + `score.py`, `val_preds_base.json`, `val_metrics_base.json`): **P 0.8396,
  R 0.7426, F1 0.7881, group-macro F1 0.7176**, F1 by arm count 3-7 0.6614 / 8-12 0.7600 / 13+ 0.8834, median
  Chamfer 2.787 px (TP 3565 / FP 681 / FN 1236).
- Test: `test_preds_base.json`, 553 uids and 5128 arms, not scored.
- These are byte-identical copies of `val_preds_single.json` and `test_preds_single.json`, which came from the same
  predictor and config through `harness/run_predictor.py` (batch 8). The val copy was re-scored locally on CPU, and
  the result is the same.
