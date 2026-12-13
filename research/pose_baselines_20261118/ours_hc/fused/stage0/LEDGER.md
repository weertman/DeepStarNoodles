# Fused network, stage 0: ledger (2026-11-20)

Frozen published Hydra (`MODELS/hydra.pt`: backbone, FPN, dense heads; eval mode, fp16) + a new arm head (design C of
`../../fusion/design/DESIGN.md`). Trained on train only (4,062 crops), selected on val only (478 crops). No test file
opened. GPU0 only (CUDA_VISIBLE_DEVICES=0), CPU taskset -c 52-63. Nothing outside this folder was written. GPU use:
r1 + r2 training about 2.1 GPU-h (partly concurrent), evaluation and benches about 0.3 GPU-h, peak 3.5 GB per run.

## Head (as built, `fused0.py`)

- Input: Hydra's stride-4 FPN map (256 ch) + its 18 dense channels at stride 4 (activated: sigmoid/tanh as in the
  decoder, embedding raw), concatenated = 274 ch at 128 x 128. Hydra runs on every augmented train batch (no cache).
- Anchor heatmap: 3 x (3x3 conv 128, GN, SiLU) + 1x1; CenterNet focal loss, one Gaussian (sigma 1 cell) per arm at
  arc fraction 0.5; ignore polygons masked.
- Proposals: 3x3 max-pool NMS on the heatmap, top K = 48 (fixed shape).
- Initial curve: 9 x 9 window (16-px spacing, +-64 px) of a 64-ch 1x1 projection + anchor heat -> MLP (512, 512) ->
  10 cubic-B-spline control points (base -> tip) as offsets from the anchor.
- Refiner: 3 iterations, separate weights. Each samples the 274 channels at 32 points on the spline (+ position
  relative to the anchor, absolute position, arc fraction), 4 residual 1-D convs (k5, dil 1/2/4/1, width 128), one
  self-attention layer across the crop's proposals (token = mean feature + control-point geometry + anchor heat),
  per-point offsets (tanh, <= 8 px) projected onto the control points by least squares (pinv of the 32 x 10 basis).
- Score: MLP on the last token + anchor heat.
- Losses: heat focal; geometry on every stage (weights 0.25 init, 0.5, 0.75, 1.0) = (symmetric Chamfer on 64 points +
  2 x base L2 + tip L2 + 0.25 x ordered point L2) / 8 px; set A = GT anchors jittered N(0, 2 px) (geometry only,
  attention among themselves); set B = the predicted top-48 peaks (geometry for peaks within 6 px of a GT mid point,
  weight 0.5; score = quality focal loss, target exp(-Chamfer / 4 px) for the Hungarian one-to-one match on final
  Chamfer <= 8 px, 0 for every other peak, peaks in ignore polygons skipped).
- Augmentation (GPU): rotation +-180 deg, scale 0.85-1.15, shift +-16 px, h-flip 0.5, black fill (as Hydra's training);
  brightness/contrast/saturation +-18-20%, gamma 0.85-1.15, grayscale 8%. Arms clipped to the frame (longest inside
  run, >= 8 px).
- Optimiser: AdamW lr 3e-4, wd 0.01, 300-step warm-up, cosine to 3%, batch 16, 40 epochs (10,120 steps), clip 10.
- 5.13 M parameters.

## Experiments

| # | what | command / output | result | decision |
|---|---|---|---|---|
| E0 | smoke test, 800 train crops, 1 epoch | `train.py --max_train 800 --epochs 1` (deleted) | runs; 0.38 s/step at batch 16 alone on GPU0 (Hydra forward dominates), 3.5 GB peak | launch full run |
| E1 | **r1**: full recipe above, seed 20261120, 40 epochs, 10,120 steps, 95 min wall (GPU0 shared with E5 for half of it and with another process) | `runs/r1/train.log` | val monitor (approx. scorer, tau grid 0.05) F1@8: ep5 0.803, ep10 0.811, ep15 0.814, ep20 0.809, ep25 0.812, ep30 0.814, ep35 0.810, ep40 0.811. Plateau from ep 10; oracle-anchor median Chamfer 2.65 -> 2.36 px | select the last epoch (no snapshot picking) |
| E2 | full val eval of r1 ep40, end to end from images, paper matcher (`hc.score`), tau and NMS swept on val | `evaluate.py` -> `runs/r1/eval_ep040.json` (ep30: `eval_ep030.json`) | **no post-processing, tau 0.35: P/R/F1@8 0.8533/0.7696/0.8093; @4 0.6305/0.5686/0.5980**. With the design's built-in 7-px Chamfer NMS, tau 0.30: @8 0.8475/0.7848/0.8150; @4 0.5905. Oracle GT anchors: F1@8 0.9498, @4 0.7840 | headline = no-NMS config |
| E3 | harness: `predictor.py` + `harness/run_predictor.py` + `harness/score.py` | `val_preds.json` / `val_score.json` (config.json), `val_preds_nms7.json` / `val_score_nms7.json` | identical to E2: F1 0.8093 (tp 3695, fp 635, fn 1106, matched Chamfer median 2.70 px, group-macro F1 0.7545, count MAE 1.61); NMS7 0.8150 (count MAE 1.43) | — |
| E4 | paired group bootstrap (180 groups, 2,000 draws) vs published decode (`anchor/ours_val.json`), stage-1 chain (`stage1/val_preds.json`), YOLO26s-pose base | `boot.py` -> `bootstrap_val.json` | stage0 - published: @8 +0.008 [+0.002, +0.014], @4 +0.013 [+0.003, +0.022]. stage0 - stage-1 chain: @8 -0.011 [-0.017, -0.005], @4 -0.010 [-0.019, -0.001]. stage0 - YOLO: @8 +0.010 [-0.000, +0.021], @4 +0.002 [-0.017, +0.020]. NMS7 - YOLO @8 +0.016 [+0.005, +0.026] | — |
| E5 | **r2**: seed replicate (seed 2), otherwise identical | `runs/r2_seed2/train.log`, `runs/r2_seed2/eval_ep040.json` | tau 0.35 no NMS: F1@8 0.8090, @4 0.5957; NMS7 tau 0.30: 0.8150 / 0.5892; oracle 0.9517 / 0.7913. Seed spread at @8 <= 0.0003 | E1's number is reproducible |
| E6 | where missed arms are lost (r1 ep40, tau 0.35) | `diag_miss.py` -> `diag_miss.json` | all arms: a top-48 peak within 6 px of the GT mid point 46.8%; some proposal's curve within 8 px 86.1%; and with score >= tau 79.2% (recall 77.0% after one-to-one). No-tip arms (n 596): 16.6% / 47.3% / 28.2% (oracle anchors recall 79.0%). < 40 px (n 352): 44.9% / 61.9% / 41.5% | proposals are the bottleneck, then the score |
| E7 | speed, GPU0 (A6000 shared with another job at 14-100% utilisation, so +-30% or worse) | `bench_head.py` -> `bench_head_nms{0,7}.json`; harness `--bench` -> `bench_harness_stage0_{1,2}.json`, `bench_harness_published_{1,2}.json` | batch 16, 5 reps: **head 2.1-3.7 ms/crop** (median 2.9; NMS7 2.4-3.6), Hydra features (fp16) 13.0-17.6 ms/crop, **Hydra + head end to end 16.0-20.2 ms/crop (50-63 crops/s)**. Harness bench at a busier moment: 34.6 / 32.0 crops/s at batch 16, batch-1 p50 28-47 ms; published Hydra + GRU (`harness/ours_predictor.py`, fp32 Hydra) in the same slots 3.4 / 3.2 crops/s (11.7 in the stage-1 bench at a quieter time) | head cost is ~15% of Hydra's; speed is Hydra-bound |

## Diagnostics on val (verifier definitions from `analysis/verifier/compute.py`)

| | stage 0, no NMS (tau 0.35) | stage 0, NMS 7 px (tau 0.30) | oracle GT anchors | published decode (same code) |
|---|---|---|---|---|
| F1 @2 / 3 / 4 / 5 / 6 / 8 px | 0.244 / 0.461 / 0.598 / 0.687 / 0.747 / **0.809** | 0.240 / 0.454 / 0.591 / 0.682 / 0.745 / 0.815 | 0.388 / 0.643 / 0.784 / 0.859 / 0.906 / 0.950 | 0.237 / 0.450 / 0.585 / 0.674 / 0.730 / 0.801 |
| P / R @8 | 0.853 / 0.770 | 0.848 / 0.785 | 0.950 / 0.950 | 0.820 / 0.784 |
| P / R @4 | 0.631 / 0.569 | 0.614 / 0.569 | 0.784 / 0.784 | 0.598 / 0.572 |
| duplicate pairs (pred-pred Chamfer <= 8) per 100 predictions | 3.07 | 0.83 | 6.77 (one curve per GT arm; GT arms themselves are close) | 6.34 |
| base offset, mean / median px (+ = starts out along the arm), 8-px matches | +0.00 / 0.00 | +0.04 / 0.00 | +0.41 / 0.00 | +2.15 / 2.00 |
| base > 5 px out | 23.9% | 24.0% | 16.6% | 34.8% |
| recall, no-tip arms (tip heat < 0.1, n 596) | 0.258 | 0.282 | 0.790 | 0.228 |
| recall, arms < 40 px (n 352) | 0.406 | 0.429 | 0.867 | 0.398 |
| predictions | 4,330 | 4,446 | 4,801 | 4,591 |

Full P/R at every tolerance: `runs/r1/eval_ep040.json`. Seed 2 gives the same picture (dup 2.86, base -0.19 px, no-tip 0.262).

## Decision

**Go.** DESIGN.md's stage-0 rule is val F1@8 >= 0.80 with no post-hoc lenses. The head reaches 0.8093 with no
post-processing at all (no NMS, no rescorer, no EndFix), 0.8090 with a second seed, +0.008 [+0.002, +0.014] over the
published decode on the same Hydra. It also fixes two of the three measured errors directly: the base offset (+2.15 ->
0.00 px on val) and duplicates (6.34 -> 3.07 per 100 predictions, 0.83 with its built-in 7-px NMS). It does not fix
the third: no-tip arms improve only from 0.228 to 0.258 recall. It stays 0.011 [0.005, 0.017] below the stage-1 chain
at @8 and 0.010 at @4. F1@4 is 0.598 (YOLO 0.596; the stage-1 rule asks for >= 0.60).

## What stage 1 (the single small network) should change

1. **Proposals are the bottleneck, not the refiner.** With GT anchors the same head reaches 0.950 / 0.784 (@8 / @4).
   With its own peaks, 14% of GT arms get no proposal whose curve lies within 8 px, and another 7% are lost to the
   score. No-tip arms are mostly a proposal failure: only 47% get a usable curve, against 79% with oracle anchors.
   In stage 1 the anchor heatmap is trained with the trunk (here it had to read frozen features never trained for
   mid-points). Add tip peaks and/or support-ridge samples to the fixed-K pool, as DESIGN.md's first mitigation.
2. **Anchors land loosely along the arm.** Only 47% of arms have a peak within 6 px of the mid point, yet 86% get a
   good curve. So train for anchor slop: jitter set-A anchors along the arm (arc fraction 0.35-0.65, plus 3-4 px), and
   assign set-B geometry when a peak lies on the GT arm, not within 6 px of its mid point.
3. **One or two refiner iterations are enough on these features.** On val the iterations move the oracle-anchor median
   Chamfer only 2.45 -> 2.36 px (fraction <= 4 px 0.777 -> 0.784), against 0.36 px on train. Use 2 and spend the time on
   proposals. Keep the spline, the weighted base loss and the base-shift capacity: they removed the base offset.
4. **Score/NMS.** The one-to-one quality focal loss plus cross-arm attention halves duplicates without NMS. The 7-px
   NMS still adds +0.006 @8. Its -0.008 @4 comes from the lower threshold that @8 selects (0.30), not from the NMS:
   at tau 0.35 NMS7 gives 0.8134 / 0.5988 against 0.8093 / 0.5980 without it. The score ranks @8 hits well but
   localisation poorly (@4 keeps rising up to tau 0.45, 0.609). Make the score target sharper at small Chamfer
   (e.g. exp(-c/2), or a 4-px term), then choose tau and NMS on both @8 and @4.
5. **Train/val shift.** Frozen-Hydra train maps are cleaner than val (train Chamfer 1.8 px vs 2.3 px val; Hydra fits
   train much better). In stage 1 the trunk is trained jointly, so keep the strong augmentation and select only on val.
6. **Speed** is Hydra-bound: the head costs about 3 ms/crop at batch 16, against 13-17 ms for Hydra-B's features. The
   end-to-end gain must come from the C-T / C-Y trunk. Stage 0 is already about 10x faster than the published Hydra +
   GRU in the same GPU slot (fp16 vs the published fp32 path, so partly precision).

## Files

`fused0.py` (head, spline, frozen Hydra), `data0.py` (GPU augmentation, targets), `train.py`, `evalcore.py`,
`evaluate.py`, `predictor.py` (harness interface; `config.json` = headline, `config_nms7.json` = with NMS),
`final_head.pt` (= `runs/r1/ep040.pt`), `boot.py`, `diag_miss.py`, `bench_head.py`. Intermediate epoch checkpoints
were deleted; no feature cache was written (Hydra ran on the fly).
