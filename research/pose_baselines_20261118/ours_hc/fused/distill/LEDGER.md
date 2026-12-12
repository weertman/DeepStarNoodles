# Fused network, distillation track: ledger (started 2026-11-25 13:57 PST)

Goal: make the fast fused network (YOLO26s trunk, 14.3 M params, 52.5 GFLOPs, stage-2 strong-augmentation recipe) learn
from the H9 fused hybrid (DINOv3 ConvNeXt-B trunk + YOLO26s neck + fused heads, 640 input, 98.8 M params; harness val
0.8218 / 0.6391). Teacher frozen, run on the same augmented train batches. Three hypotheses, one per run, 80 epochs:
(1) its 18 dense maps, (2) its anchor heatmap, (3) its final curves and scores.
References (harness val, F1@8 / F1@4, single checkpoints): strong-aug control **A 0.8064 / 0.6142**; strong aug + Hydra-map
distillation **F 0.8033 / 0.6211**; E22 0.8024 / 0.6084; H9 teacher 0.8218 / 0.6391.
Rules: single checkpoints only; train on train, select on val; no test file opened. GPU1 only (CUDA_VISIBLE_DEVICES=1),
CPUs 24-35, < ~24 GB.

## Setup

- `code/` copied from `fused/stage2/code`; paths point to `distill/`; `net.py` also carries the ssl track's `HybridTrunk`
  (so the H9 checkpoint loads here). Teacher check (`scratch/teacher_check.py`): H9 through `distill/code/net.py`
  reproduces its own val monitor exactly (no-NMS approximate scorer best@8 0.8154, @4 0.6338 = ssl ledger ep 16).
- Dense-target cache rebuilt in `cache/` (`targets.py --split train` 119 s, `--split val` 60 s; 13 GB; delete at the end).
- `train.py`: stage-2 trainer + `--kd_maps --kd_emb --kd_anchor --kd_curve --kd_score` (single student).
- `train_multi.py` (used for the runs): several students in ONE process, sharing the augmented batch stream and ONE teacher
  forward per batch; each student has its own weights, optimizer, EMA, log, checkpoints (`runs/<name>/`), and the
  checkpoint `args` are a normal single-run args dict, so `predictor.py` / `evalrun.sh` work unchanged. Same losses and
  schedule as `train.py`; EMA update via `torch._foreach_*` (same arithmetic) and loss logging without per-step host syncs.
- `zstore.py`: the dense-target cache as a lossless in-RAM zlib store (0.24 GB instead of 11.7 GB; checked bit-identical
  to the .npy cache); `data.py` reads it when present; a one-thread prefetch decompresses the next batch while the
  current one trains. Reason: the machine's page cache was being evicted (swap full, load ~60-90), and memmap batch reads
  took 1-6 s.
- Throughput history (all GPU1, shared with another user's job that swings between idle and 95% SM):
  (i) two single-student processes (d1_maps, d3_curves), 14:29-14:45: ~2.4 s/step each, 23.5 GB together -> ~14 h for two
  runs, a third would exceed ~24 GB; stopped after 150 steps (`scratch/aborted_pair1/`).
  (ii) one process, 4 students (paired control c0 + d1 + d2 + d3), 14:47-14:58 on the memmap: ~4.2 s/step (memmap reads);
  stopped (`scratch/aborted_m1/`). (iii) same with the zlib store, 15:10-15:26: 5-6 s/step while the other job ran at
  55-95% SM -> 34 h, stopped (`scratch/aborted_m1b/`). Profile under that load (`scratch/prof.py`): teacher dense forward
  ~0.2-0.46 s, one student's dense fwd+bwd alone ~0.35 s per batch of 16.
  (iv) M1 = 3 students (d1, d2, d3), no in-process control (the control is A, as the task asks): launched 15:28,
  1.3-2.5 s/step while the other job idled, 4.9-5.7 s/step when it ran at 55-98% SM (our share fell to 14-33%). (v) **C0 = the control recipe alone** in a second process (`launch_multi.sh c0 "c0_control:"`, no
  teacher), launched 15:45, 9.5 GB (both processes 23.7 GB). Same seed and the same numpy augmentation stream as M1 (all
  augmentation draws come from the numpy rng in `prep`, which does not depend on the students; only per-pixel noise uses the
  CUDA rng), and the same head initialisation as A and as the first M1 student. So C0 is a near-paired control for M1, and
  C0 vs A (same recipe, different code path / CUDA noise) measures the run-to-run noise directly.
  **Stopped at 16:05 after 650 steps** (`scratch/aborted_c0/`): the other user's job went to 55-75% SM, and with three
  contexts on GPU1 M1 fell to 5.7 s/step (ETA > 30 h); C0 alone ran 2.1 s/step. With GPU1 time-sliced against a job that
  keeps half the GPU, the three hypotheses fit in the budget only without the extra control; A stays the control.
- **Host-sync removal (same math), 16:05-16:40.** Under time-slicing every host sync empties our queue and hands GPU1 to
  the other job (a kernel + sync round trip cost ~3 ms there). Changes, each checked against the original
  (`scratch/equiv_test.py`: identical values, embedding-loss gradient max diff 1e-10): score-target matching does the
  per-image Chamfer matrices in one batched cdist and ONE device-to-host copy (Hungarian on the host as before); Hydra's
  discriminative embedding loss without the per-image `torch.unique` loop (`losses.embedding_loss_batched`: scatter_add
  over all pixels, background routed to 4,096 spread dump bins; fwd+bwd 613 ms -> 36 ms at batch 16 on the shared GPU,
  `scratch/emb_variants.py`; a one-hot bmm version was 238 ms); anchor heat targets with one host copy; geometry-loss
  logging values kept on the GPU; `Augmenter.occlude` reads the ignore areas and support map from one host copy instead of
  a sync per box test (same decisions, same rng draws). Profiles: `scratch/prof_out{,2,3}.txt` (torch.profiler, 4 steps,
  batch 8, teacher + d3 student; the original embedding loss was the largest single cost after the convolutions).
  M1 restarted twice for this (`scratch/aborted_m1c/`: stopped at step 950, `scratch/aborted_m1d/`: step 400).
  **Final M1 launched 16:39**: 2.6 s/step with the other job at 50-60% SM (previous code 3.2-3.4 s/step at the same load),
  12.2 GB.

## Distillation losses (on top of the unchanged stage-2 strong-aug losses)

- (1) **maps** (`kd_maps 1.0`, `kd_emb 0.5`): Hydra's dense loss (published `hydra_loss`, ignore regions excluded) of the
  student's 10 geometry / landmark maps against H9's activated maps upsampled to 512 (exactly what stage-2's Hydra
  distillation E / F did, teacher swapped), plus the 8 embedding channels: MSE to H9's raw embedding at stride 4, weighted by
  H9's support probability (ignore regions excluded).
- (2) **anchor** (`kd_anchor 1.0`): quality-focal BCE of the student's anchor logits to sigmoid(H9 anchor logits) on the shared
  160x160 grid (both nets at 640 input), |p - t|^2 modulated, ignore cells excluded, normalised by the number of GT peaks.
- (3) **curves** (`kd_curve 0.5`, `kd_score 1.0`): H9's arm head (frozen) is run on the student's own set-B proposals (same anchor
  positions and types; the proposal heat value read from H9's anchor / tip maps at those positions), so every student
  proposal has a matched teacher curve and score. Curve loss = stage-2 geometry loss (Chamfer + 2 x base + tip + 0.25 x ordered,
  all refiner stages) to H9's final curve, weighted by H9's score; score loss = quality-focal BCE to H9's score. Ignore cells
  excluded.

## Experiments

| # | hypothesis / one change | run | val (F1@8 / F1@4) | decision |
|---|---|---|---|---|
| M1 | one process, 3 students, 80 epochs, seed 20261120, 16:39-03:05 (10.4 h; 1.2-2.6 s/step for the three, by GPU1 load) (`code/launch_multi.sh m1 ...`): **d1_maps** (1), **d2_anchor** (2), **d3_curves** (3); each = control A's recipe + one distillation term | `runs/{d1_maps,d2_anchor,d3_curves}/` | see rows below | |
| C0 | **paired control**: stage-2 strong-aug recipe (= A) through `train_multi.py` (no teacher), same seed and numpy augmentation stream as M1, second process. First try 15:45-16:05 stopped (GPU share, `scratch/aborted_c0/`); relaunched 18:49 when the other user's job had left GPU1; 0.8 s/step, done 23:24 (4.6 h) | `runs/c0_control/` | monitor ep 10-80: 0.756 / 0.767 / 0.771 / 0.783 / 0.781 / 0.788 / 0.785 / 0.790 (A: 0.761 ... 0.792). evalvar ep80 best@8 NMS5 tau 0.25 0.8052 / 0.6116. **Harness ep80 at the @8 point 0.8043 / 0.6112** (P 0.868, R 0.750); at the sum point (NMS5 tau 0.26) 0.8032 / 0.6141. ep60 0.8050 / 0.6099, ep70 0.8034 / 0.6114 (by8). Dense: Dice 0.637, base / tip recall6 0.768 / 0.761 | **reproduces A** (0.8064 / 0.6142): C0 - A = -0.002 / -0.003, i.e. the run-to-run noise of this recipe is ~+-0.003 at both tolerances. The reference for M1 below |
| D1 | **(1) d1_maps** (H9's 18 dense maps) | `runs/d1_maps/` | monitor: 0.750 / 0.771 / 0.780 / 0.782 / 0.790 / 0.792 / 0.793 / **0.794** (@4-best 0.630, highest of M1). evalvar ep80 best@8 NMS6 tau 0.23 0.8049 / 0.6102. **Harness ep80 @8 point 0.8038 / 0.6115** (P 0.850, R 0.763); sum point (NMS6 tau 0.25) 0.8007 / 0.6171. ep70 by8 0.8052 / 0.6168, sum 0.8034 / 0.6202; ep60 by8 0.8031 / 0.6115. Dense: Dice **0.616** (C0 0.637), base / tip recall6 0.778 / 0.756, mouth 0.905. Train loss: geoA 6.07 vs C0 7.00 at the last step | **null**: vs C0 -0.001 / +0.000 at the @8 point, -0.003 / +0.003 at the sum point. Unlike stage-2's Hydra-map distillation (E: base recall +0.052), H9's maps do not move the student's base / tip maps (H9's own are weaker than Hydra's: base / tip 0.807 / 0.792 vs 0.842 / 0.832, ssl ledger) and the support Dice drops |
| D2 | **(2) d2_anchor** (H9's anchor heatmap) | `runs/d2_anchor/` | monitor: 0.760 / 0.777 / 0.775 / 0.784 / 0.784 / 0.784 / 0.785 / 0.789. evalvar ep80 best@8 = best sum, NMS5 tau 0.25 0.8037 / 0.6178. **Harness ep80 0.8031 / 0.6170** (P 0.867, R 0.748). ep70 0.8001 / 0.6150, ep60 0.7990 / 0.6138 (by8). Dense: Dice 0.640, base / tip 0.795 / 0.766 | **null**: vs C0 -0.001 / +0.006 at the @8 point (+0.000 / +0.003 at the sum point): within the +-0.003 noise at 8 px, at most a small 4-px gain |
| D3 | **(3) d3_curves** (H9's final curves + scores on the student's proposals) | `runs/d3_curves/` | monitor: 0.757 / 0.769 / 0.775 / 0.784 / 0.787 / 0.791 / 0.789 / 0.790. evalvar ep80 best@8 NMS5 tau 0.24 0.8070 / 0.6120. **Harness ep80 @8 point 0.8076 / 0.6129** (P 0.867, R 0.756); sum point (NMS5 tau 0.27) 0.8036 / 0.6196. ep70 by8 0.8056 / 0.6170, sum 0.8014 / **0.6249**; ep60 by8 0.8064 / 0.6140, sum 0.8056 / 0.6207. Dense: Dice 0.639, base / tip 0.790 / 0.758. Last-step teacher-curve Chamfer on the student's proposals (score-weighted) 2.1 px | **+0.003 / +0.002 vs C0** at the @8 point (+0.000 / +0.006 at the sum point): the best F1@8 single checkpoint of the track (0.8076 vs A 0.8064), but within the noise. `best/` candidate |
| D4 | **round 2: (1)+(2)+(3) together** (`d4_all`, same weights as D1-D3; not a single hypothesis, run because each term alone gave a small 4-px gain; launched by `code/after_m1.sh` when M1 ended), one student + teacher, 03:05-07:13 (4.1 h, 0.6-0.8 s/step with GPU1 otherwise free). Same seed, augmentation stream and head init as C0 | `runs/d4_all/`, **`best/`** | monitor ep 10-80: 0.763 / 0.771 / 0.783 / 0.784 / 0.790 / 0.792 / 0.794 / 0.792 (C0 0.756 ... 0.790; @4-best 0.588 ... 0.628). evalvar ep80 best@8 NMS5 tau 0.24 0.8109 / 0.6217; sum NMS5 tau 0.25 0.8099 / 0.6243. **Harness ep80 at the @8 point: F1@8 0.8121 (P 0.864, R 0.766), F1@4 0.6209**; @2/3/5/6 0.268 / 0.482 / 0.699 / 0.755; Chamfer median 2.58 px; group-macro 0.740; count MAE 1.72. Sum point 0.8091 / 0.6229. ep70 by8 0.8089 / 0.6194 (sum 0.8077 / 0.6250); ep60 by8 0.8067 / 0.6231 (sum 0.8040 / **0.6286**). Dense: Dice 0.618, base / tip 0.776 / 0.757. Agreement with H9 (val) 0.878, teacher-only arms 389 (C0 446) | **best single checkpoint of the track**: vs the paired control C0 +0.008 / +0.010 at the @8 point and +0.006 / +0.009 at the sum point; ahead of C0 at every snapshot (ep 60 / 70 / 80, both points, both tolerances: +0.002 to +0.013); vs A +0.006 / +0.007, vs F +0.009 / +0.000, vs E22 +0.010 / +0.013. One seed: the 8-px gain is ~2-3x the C0-vs-A noise (+-0.003), the 4-px gain ~3x. `best/` = this checkpoint |
| G1 | **student vs teacher agreement** (`code/agree.py`, CPU, harness prediction files at the @8 points; teacher = H9 at its @8 point, 0.8269 / 0.6248): student kept curves scored against the teacher's kept curves, and GT arms found at 8 px by teacher only / student only | `analysis/agree_ep080_by8.txt` (val), `analysis/agree_train1000_ep080_by8.txt` (first 1,000 train crops, no augmentation; `analysis/train1000*.json`) | **val** agreement F1@8 with H9: C0 0.870, A 0.873, F 0.869, D1 0.874, D2 0.870, D3 0.872. GT arms (4,801) found by the teacher only: C0 446, A 433, F 470, D1 **411**, D2 456, D3 444; by the student only: 210 / 239 / 223 / 238 / 211 / 239. **train**: agreement C0 0.902, D1 0.907, D2 0.906, D3 0.909; teacher-only arms (of 10,894) C0 1,079, D1 928, D2 1,035, D3 958; teacher recall at 8 px 0.913 vs students 0.833-0.850 | distillation moves the students toward H9 only a little, and less on val than on train (D1: teacher-only arms -14% on train, -8% on val; D3 -11% / 0%). The ~440 val arms H9 finds and the fast network misses are not handed over by matching its maps, anchors or curves at these weights |
| S1 | speed of `best/` (`code/bench.sh best/config.json d4best`: harness `run_predictor --bench`, batch 1 / 16 / 32, 160 crops, interleaved with E22, 2 reps; GPU1 with no other job at that moment) | `runs/bench_{e22_d4best,d4best}_{1,2}.json`, `best/complexity.json` | **d4 b1 115 crops/s (p50 8.6 ms), b16 160 / 160, b32 197 / 200 crops/s; E22 b1 118-125 (7.8-8.2 ms), b16 171 / 177, b32 180 / 208.** Harness `complexity.py`: 14,284,782 params, 52.48 GFLOPs / crop, 57.5 MB checkpoint | same network as E22 / A (distillation is training-only): same speed within the bench noise. H9 (teacher) for scale: 98.8 M params, 295 GFLOPs, 59 / 85 crops/s at batch 1 / 32 on a quiet A6000 (ssl track) |

Harness verification of `best/` (`best/predictor.py` + `best/config.json` -> `run_predictor.py` -> `score.py`, rerun from the copied
checkpoint): F1@8 0.8121 (P 0.864, R 0.766; `best/val_score.json`), F1@4 0.6209 (`best/val_score_tols.json`); `best/config_sum.json`
(NMS5 tau 0.25) 0.8091 / 0.6229 (`*_sum.json`).

## Summary (val, harness = `run_predictor.py` + `score.py`; single checkpoints only; ep 80 unless noted)

| run | change vs the strong-aug recipe | harness @8 point (F1@8 / F1@4) | harness sum point | vs C0 (@8 point) | dense base / tip recall6 | val agreement with H9 @8 |
|---|---|---|---|---|---|---|
| A (stage 2) | none | 0.8064 / 0.6142 | | +0.002 / +0.003 | 0.766 / 0.761 | 0.873 |
| F (stage 2) | published-Hydra map distillation | (NMS5 tau 0.25) 0.8033 / 0.6211 | same | -0.001 / +0.010 | 0.832 / 0.788 | 0.869 |
| C0 (paired control) | none | 0.8043 / 0.6112 | 0.8032 / 0.6141 | 0 | 0.768 / 0.761 | 0.870 |
| D1 (1) H9 maps | 18 dense maps | 0.8038 / 0.6115 | 0.8007 / 0.6171 | -0.001 / +0.000 | 0.778 / 0.756 | 0.874 |
| D2 (2) H9 anchor | anchor heatmap | 0.8031 / 0.6170 | 0.8031 / 0.6170 | -0.001 / +0.006 | 0.795 / 0.766 | 0.870 |
| D3 (3) H9 curves | final curves + scores | 0.8076 / 0.6129 | 0.8036 / 0.6196 | +0.003 / +0.002 | 0.790 / 0.758 | 0.872 |
| **D4 (1)+(2)+(3)** | all three | **0.8121 / 0.6209** | 0.8091 / 0.6229 | **+0.008 / +0.010** | 0.776 / 0.757 | **0.878** |
| H9 (teacher) | | 0.8269 / 0.6248 | 0.8218 / 0.6391 | | 0.807 / 0.792 | 1 |

## What the distillation track shows

1. **Each distillation target alone is null at 8 px** against a paired control (D1 -0.001, D2 -0.001, D3 +0.003 at the @8 point;
   the run-to-run noise of the recipe, C0 vs A, is ~+-0.003). At 4 px the anchor (D2) and curve (D3) targets give +0.002 to
   +0.006, within ~2x the noise.
2. **All three together (D4) are better than any one**: +0.008 / +0.010 over C0 at the @8 point, ahead at every snapshot and both
   operating points. 0.8121 / 0.6209 is the best fast single checkpoint so far (A 0.8064 / 0.6142, F 0.8033 / 0.6211, E22 0.8024 /
   0.6084), at the same 14.3 M params / 52.5 GFLOPs / ~115 (b1) and ~200 (b32) crops/s. One seed only; the gain is 2-3x the
   noise estimate, so it is probably real but small. It closes ~35% of the gap to H9 at 8 px (0.8043 -> 0.8121 of 0.8269) and ~70%
   at 4 px at the @8 points (0.6112 -> 0.6209 of 0.6248).
3. **H9's dense maps are a weaker teacher than the published Hydra's**: stage-2's Hydra-map distillation moved the student's base
   recall 0.777 -> 0.829; H9's maps (D1) move it 0.768 -> 0.778 and lower the support Dice 0.637 -> 0.616. H9 is better than Hydra
   end-to-end but its own maps (stride 4, upsampled) are softer than Hydra's (base / tip 0.807 / 0.792 vs 0.842 / 0.832).
4. **The students imitate H9 only slightly better than the control does.** Agreement F1@8 with H9's kept curves: C0 0.870 vs
   D1-D3 0.870-0.874, D4 0.878 (val); 0.902 vs 0.906-0.912 on 1,000 train crops. Of the val GT arms H9 finds and C0 misses (446), D4
   recovers 57 (389 left); on train 1,079 -> 911. H9's train recall at 8 px is 0.913 against 0.833-0.850 for the students, so even on
   the crops it was distilled on, the 14 M network does not reproduce the teacher's decisions: distillation at these weights adds
   a little signal, it does not transfer H9's advantage. All distilled students fit the GT losses better on train (last-step geoA
   6.0-6.4 vs C0 7.0) without a matching val gain, as with stage-2's E.

## Next (not run; budget)

- Seeds: a second seed of D4 and of C0 (4.1 h and 4.6 h on a free GPU1) would settle whether +0.008 / +0.010 holds.
- Heavier distillation weights (curve / score x2-4) or teacher-only targets late in the schedule; feature-level distillation of
  H9's PAN outputs into the student's PAN (same YOLO26s neck shapes in both, so a 1x1 adapter-free L2 is possible).
- H9 as a pseudo-labeller of unannotated neighbour stars (ignore regions), which the student currently never learns from.

## Files

`code/`: copied from stage 2, then `train.py` (`--kd_*`, single student), **`train_multi.py`** (the runs: several students, one
shared augmented batch stream and one teacher forward), `launch_multi.sh`, `zstore.py` (lossless in-RAM target store), `losses.py`
(`embedding_loss_batched`, `geo_loss_t`), `data.py` (`heat_target_batched`, sync-free `occlude`), `chain_eval.sh` / `eval_c0.sh` /
`eval_d4.sh` / `after_m1.sh` (evaluation and round-2 chains), `evalrun.sh` (evalvar -> sum-point harness), `by8.sh` (harness at the
@8 point), `bench.sh` (E22-interleaved bench on GPU1), `agree.py` (student vs teacher), `collect.py` (`results.jsonl`).
`runs/<run>/`: `train.log`, `monitor.json`, `ep0{60,70,80}.pt` and their `_evalvar/_config/_choice/_preds/_score/_tols` and `_by8_*`
files, `dense_ep080.json`; `runs/multi_*.log|stdout`, `chain_eval*.log`, `eval_*.log`, `bench_*.json`. `analysis/`: agreement files,
`train1000.jsonl` (first 1,000 train rows with absolute image paths) and the train-subset predictions. `best/`: `predictor.py`,
`config.json` (d4 ep80, NMS5 tau 0.24), `config_sum.json` (NMS5 tau 0.25), `d4_all_ep080.pt`, `val_*`, `complexity.json`.
`scratch/`: teacher check, profiles, equivalence tests, logs of the stopped attempts (their checkpoints deleted).
**`cache/` (13 GB) deleted at the end**; rebuild with `code/targets.py --split train` / `--split val` and `code/zstore.py --split train`
before any further training (`evaluate.py` needs `cache/val_*.npy`). Earlier snapshots (ep 10-50) and `last.pt` deleted.
Nothing left running. GPU1 only, CPUs 24-35; peak 24.5 GB on GPU1 for ~4.5 h (M1 + C0), otherwise <= 16 GB. No test file opened;
nothing outside `ours_hc/fused/distill` edited (H9 and the stage-1 / stage-2 files only read).
Wall: 13:57 2026-11-25 to ~07:50 2026-11-26 (~18 h).
