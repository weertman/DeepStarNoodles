# One network for arm tracing: design (no training), 2026-11-20

Goal: one network that finds arms the way detectors do (each arm becomes an instance in one parallel pass, with few
duplicates), keeps our dense maps (support, centreline, direction, progress, landmarks, base and tip, arm identity
embedding), and drops the recurrent GRU tracer. Training should be a single parallel pass, so that one experiment
takes hours rather than days. Inference should be at least as fast as YOLO26s-pose, with fewer parameters than our
91 M Hydra.

Every number below is on val or train. No test file was opened, nothing was trained, and nothing frozen was changed.
The measurements behind them are in this folder (see LEDGER.md).

---

## 1. Why the current pipeline is slow to hill-climb

| | ours (Hydra + GRU) | YOLO26s-pose |
|---|---|---|
| training for one complete model | about 32 GPU-h: Hydra 23.6 h (194 epochs, 98 k steps at batch 8, ConvNeXt-B fine-tuned), then the tracer 8.5 h | 2-5 h per run (e012: 90 epochs in total) |
| how a change reaches val F1 | change Hydra, then retrain the tracer on the new Hydra's outputs, then decode | one run, then score |
| experiments in the baseline campaign | in practice only decoding and post-processing on frozen models (stage 1) | 72 logged runs and variants in about 30 GPU-h |

The time is lost in three places.

1. **The two stages depend on each other.** The tracer learns from Hydra's outputs: every training cycle reruns frozen
   Hydra on freshly augmented images. Any change to Hydra (targets, losses, backbone, resolution) therefore needs a new
   tracer before its effect on arm F1 can be measured. That is 32 GPU-h before you learn whether one idea worked, so a
   day of GPU time buys less than one data point. The baselines got 39-134 data points in the same campaign.
2. **The tracer is sequential by construction.** Each walker takes up to 128 steps of 0.5-6 px, and every step
   depends on the previous one. Training runs at batch 1 (120,000 updates over 30 cycles), with a rollout ramp so the
   GRU learns to recover from its own mistakes. This cannot be spread across a GPU the way a convolution over all
   pixels can. At inference the GRU trace takes 65-71 ms per crop in the reference code.
3. **Neither stage is trained on the measure we report.** Hydra minimises pixel losses, and the tracer imitates steps.
   Arm-level decisions (is this an arm, is it a duplicate, where does it start) are made by seed gates and suppression
   rules after training. Stage 1 (LEDGER in `../../stage1`) could therefore only climb by adding learned post-hoc
   parts: a rescorer, a pair NMS and EndFix, which took F1@8 from 0.8015 to 0.8201. It then hit a ceiling. The errors
   that remain are in the model, and only retraining can reach them:
   - **Missing tip seeds.** On val, 596 of the 4,801 GT arms (12%) have tip heat below 0.1 at the GT tip, and the
     tracer recalls only 22.5% of them (YOLO 28.2%). The recall lens found 337 short arms with no tip response.
   - **Duplicates.** There are 6.1 near-identical pairs per 100 predictions, against 0.5-1.7 for the other methods.
   - **The base.** Our arms start 3.0 px further out than the annotated base (Keypoint R-CNN: 0.5 px), and this is the
     largest geometric difference found in VERIFIED.md.

Since the tracer is both the slow part and the source of the seed and duplicate errors, the design replaces it with
an instance head that is trained jointly with the dense heads.

## 2. Evidence the design rests on

| finding | number (val unless noted) | file |
|---|---|---|
| **Our dense maps see arms that our tip seeds miss.** | Of the 596 arms with tip heat < 0.1, 70% have support > 0.5 at the arm's mid-point (84% have centreline > 0.3). Of the 787 arms both methods miss, half have no tip response; 62% of those have mid-arm support > 0.5. | `seedcov.log` |
| **YOLO wins partly where tips are invisible.** | Of the 314 arms only YOLO finds, 34% have tip heat < 0.2, against 17% of all arms. | `seedcov.log` |
| **Apart from tips, the two methods' errors look independent.** | Union recall gains are similar in every stratum: arm length, touching or not, arm count, source family. For example: < 40 px 0.39/0.34 → union 0.46; touching 0.63/0.63 → 0.74; 13+ arms 0.89/0.86 → 0.92. So a single fused model should not expect the union recall of 0.836. A realistic target is the better of the two plus a few points. | `comp.log` |
| **The arm's mid-point is a safe anchor; the base is not.** | Train1000 labels: another arm's anchor lies within 4 px for 0.14% of arms at arc fraction 0.5. At the base the figure is 12.5% (62% within 8 px). At the tip it is 0.25%. A stride-4 heatmap with one peak per arm at the mid-point is therefore almost collision-free. This matches what the baselines found: SLEAP's August anchor lay off the arm, its n4 on-arm anchor worked, DLC needed `DLC_CENTER=mid`, and distal boxes were worse in YOLO. | `anchor_stats.log`, method READMEs |
| **A short curve code loses almost nothing.** | Chamfer of the curve code to GT (1,500 val arms; the scorer's 2-px resampling alone costs about 0.25 px): K = 12 straight segments 0.35 px (p95 0.51); K = 16 0.31 px; cubic B-spline with 10 control points 0.31 px (p95 0.43; long arms 0.37). At 8 or 4 px tolerance the curve code is not what limits accuracy. A spline is smooth by construction, which keeps the low curvature error that VERIFIED.md credits to dense traces (G7). | `repr_ceiling.log` |
| **A parallel whole-arm decoder already came close to the GRU.** | The October one-shot study (DeepNoodleTracker, old split and old evaluator; shelved for the paper): it took Hydra tip seeds and predicted 32 points per arm in one pass. Non-Sleepy val F1 0.838 against GRU 0.850 on the same seeds (−0.012) and 0.856 with the GRU's own rules (−0.017). Decoding 35 vs 96 ms/image. Geometry learned within about 5 of 30 cycles. Its failure was the seed-level "real tip" head: train BCE reached 0.001 while the held-out median probability was 0.02, so arm decisions had to fall back on Hydra's seeds. | `DeepNoodleTracker/runs/oneshot_polyline_decoder_20261011/readout/` |
| **Given correct anchors, predicting the whole arm is easy.** | SLEAP's centred-instance model given GT anchors reached F1 0.941. Its losses came from anchor placement. | `methods/sleap/final/README.md` |
| **What did not help the baselines.** | YOLO: NMS-free vs NMS was a tie once a Chamfer de-dup was on; yolo26m did no better at the campaign's schedules. Keypoint R-CNN: misses were mostly correct candidates that NMS dropped for a worse duplicate. DLC: plain offset regression let the tip drift 15-25 px. Stage 1 here: ridge snapping and output smoothing were rejected in the shape lens; a learned pair NMS beat plain Chamfer NMS by about 1.5 recall points on packed arms. | READMEs, lens LEDGERs |

## 3. Candidate architectures

Every candidate keeps Hydra's 18 dense channels as outputs (10 geometry channels and an 8-D embedding, at stride 4,
upsampled bilinearly as in Hydra), trained with Hydra's own losses and weights. The candidates differ only in how arm
instances are formed. Sizes and speeds were measured on randomly initialised versions of each design
(`arch_probe.py`, `arch_probe.json`):

- **FLOPs**: the harness counter (`torch.utils.flop_counter`, the same counter that gives 255 GFLOPs for Hydra-B, and
  259 for ours including the tracer, in `complexity/`).
- **Speed**: network-only throughput, fp16, batch 16, on GPU 1 (an A6000 shared with the running stage-2 job, so
  ±30% noise). YOLO26s-pose's own network (e012, 800 × 800 canvas, half precision) was timed in the same process.
  The harness figure of 76 crops/s for YOLO is end to end, on an A5000; its network alone runs at 300-420 crops/s
  here, so pre- and post-processing dominate YOLO's harness time.

| design | backbone | params | GFLOPs/crop | network crops/s, b16 (two runs) |
|---|---|---|---|---|
| YOLO26s-pose network (reference) | CSP, COCO-pose | 11.2 M | 36 (harness) | 419 / 303 |
| published Hydra-B (no tracer) | DINOv3 ConvNeXt-B | 90.9 M | 255 | 73 / 75 |
| **C-Y**: anchors + curve refiner on the YOLO26s trunk, 640 px input | YOLO26s backbone + PAN (e012 init) | **13.2 M** | **35.0** | 306 / 244 |
| C-Y at 512 px input | same | 13.2 M | 23.6 | 324 / 354 |
| **C-T**: anchors + curve refiner | DINOv3 ConvNeXt-T (weights cached locally) | **32.3 M** | **59.5** | 209 / 185 |
| C-S | DINOv3 ConvNeXt-S | 53.9 M | 103.6 | 129 / 131 |
| **A-T**: arm queries (DETR-style) | DINOv3 ConvNeXt-T | 35.9 M | 58.3 | 178 / 192 |
| **B-T**: per-pixel arm head (YOLO-style) | DINOv3 ConvNeXt-T | 29.6 M | 62.0 | 185 / 186 |

All of these are 1.6-7× smaller than Hydra and 2.5-4× faster as networks. The C-Y design is also the same size and
cost as YOLO26s-pose. Whether a design beats YOLO's 76 crops/s end to end depends on keeping the post-processing on
the GPU (see §5).

### Shared trunk and dense heads (all candidates)

- **Backbone.** Either DINOv3 ConvNeXt-T (strides 4/8/16/32, channels 96-768) or the YOLO26s backbone + PAN neck
  (layers 0-22 of e012, which was itself fit only on train; strides 8/16/32 plus layer 2 at stride 4).
- **Neck.** A light FPN: 128 channels at strides 8, 16 and 32, and a thin 64-channel stride-4 map (two 3×3
  GroupNorm-SiLU convs) for the dense heads and fine point sampling. Hydra's neck is 256 channels at stride 4, and
  that neck and its heads are about 80% of Hydra's non-backbone cost.
- **Dense heads.** Two residual heads at stride 4 with 64 hidden channels:
  - head 1 (11 outputs): support, centreline, dx, dy, progress, arm base, arm tip, **arm anchor** (new), mouth,
    madreporite, anus;
  - head 2: the 8-D arm embedding.

  Losses are Hydra's: support BCE + Dice, centreline focal BCE, L1 on the vectors and progress inside the support,
  peak-weighted MSE on landmarks and ends (weights 1/3/1/10/10), and the discriminative embedding loss (weight 0.5).
  The anchor heatmap uses a CenterNet focal loss on one Gaussian (σ = 1 cell) per arm, placed at arc fraction 0.5.

### (a) Arm queries with a set loss (DETR-style)

- **Inputs / outputs.** Image → dense maps + Q = 40 arm slots (train labels have at most 26 arms per crop, p99 20).
  Each slot gives a cubic B-spline with M = 10 control points (base → tip) and an existence logit.
- **Decoder.** Six layers of width 256. Each layer runs:
  1. self-attention among the slots;
  2. cross-attention to the stride-16 map (32 × 32 tokens);
  3. point sampling: the stride-4 features, the 19 dense channels and the stride-8 features are read at 16 points on
     the slot's current curve;
  4. an FFN.

  Every layer regresses a correction to the control points (iterative refinement, as in Deformable-DETR).
  Slots start either as learned queries or as the top-40 peaks of the anchor heatmap ("two-stage" initialisation).
- **Losses.**
  - Hungarian matching of slots to GT arms. The cost is symmetric Chamfer (on 64 points sampled from the spline)
    / 8 px, plus the L1 distance of the two end points, plus a focal class cost.
  - Matched slots: Chamfer + end-point L1. All slots: quality-focal BCE with target exp(−Chamfer / 4 px).
  - Deep supervision on all six layers, plus denoising queries (noised GT curves, as in DN-DETR) to speed
    convergence.
- **Instances and de-duplication.** Done by the set loss: one slot per GT arm, so duplicates are trained away
  directly. No NMS is needed in principle; keep a 7-px Chamfer NMS as a safety net.
- **How the dense maps refine geometry.** Each layer reads support, centreline, direction, progress and base/tip heat
  at the slot's points, so the dense maps steer every refinement step. The dense losses also shape the shared
  features.
- **Cost.** 35.9 M params, 58 GFLOPs, network ~180-190 crops/s. Training: DETR-style models need many epochs even
  with denoising and two-stage initialisation. Expect 100-150 epochs of 4,062 crops, roughly 6-10 h on one A6000.
- **Risks.**
  - Convergence on 4,062 images is the main one.
  - Learned queries spread over the crop and can stay unmatched for a long time.
  - The one-shot study shows that a learned existence score can overfit badly (train BCE 0.001, held-out median
    0.02). Mitigate with quality targets, label smoothing and selecting the threshold on val.
  - Bigger to hill-climb, because Hungarian matching adds knobs.

### (b) Per-pixel arm head (YOLO26-style, anchor-free)

- **Inputs / outputs.** Image → dense maps + a per-cell arm prediction on the stride-8 and stride-16 grids
  (64² + 32² = 5,120 cells). Each cell predicts a score and K = 16 points as offsets from the cell, scaled by stride.
  The two branches are decoupled, as in YOLO.
- **Assignment.** This is where B differs from YOLO-pose. Candidate positive cells must lie on the arm: inside the
  GT arm's support band, between arc fractions 0.2 and 0.8, never the box centre. Among them, the top-k cells by
  quality (exp(−Chamfer of the cell's predicted curve / σ) × score) are positives, as in TAL. YOLO26's dual heads are
  kept: a one-to-many head for training signal and a one-to-one head for NMS-free inference.
- **Losses.**
  - Points: L1 + OKS with σ = 0.2 and gain 24 (the YOLO ledger's best single change, +0.008).
  - Chamfer on the 16-point polyline, plus an end-point L1 with extra weight on the base.
  - Score: quality-focal BCE.
- **Instances and de-duplication.** The one-to-one head plus a 7-px Chamfer NMS (the YOLO ledger shows the two tie).
- **How the dense maps refine geometry.** Post-hoc only: snap the 16 points to the centreline ridge along the
  normal, then extend or trim the ends with the base and tip heatmaps. Alternatively, add one pass of C's refiner
  (below), which turns B into a C with a different proposal stage.
- **Cost.** 29.6 M params, 62 GFLOPs, network ~185 crops/s (C-T backbone). Training is about like YOLO: 60-90 epochs,
  roughly 4-5 h.
- **Risks.**
  - It inherits YOLO's known weaknesses. Short arms (< 40 px, recall ~0.34) get low score targets because the
    assigner scales with object size. The score calibration limits recall more than localisation does.
  - Ridge snapping was tried on our traces and rejected (shape lens), so the dense-map refinement may add nothing.
    The dense heads would then only be auxiliary tasks.
  - Packed parallel arms: neighbouring cells on adjacent arms predict similar curves.

### (c) Mid-arm anchors + a parallel curve refiner (recommended)

This is CenterNet-style proposals followed by "snake"-style contour refinement (Deep Snake / E2EC for closed contours;
CondLaneNet / BézierLaneNet for open lane curves), adapted to arms and fed with our dense maps.

- **Inputs / outputs.** Image → dense maps (19 channels at stride 4) + up to 48 arms per crop. Each arm is a cubic
  B-spline with 10 control points (base → tip) plus a score. Each arm also gets an identity vector: the mean of the
  dense embedding along the arm, so `arm identity` stays available to downstream code.
- **Proposals.** Peaks of the arm-anchor heatmap: a 3×3 max-pool NMS, then the top 48. Optionally, tip-heatmap peaks
  are added to the pool, as stage 1's wider seed pool helped (+0.004 F1@8). Both run on the GPU and use a fixed K, so
  batches keep a static shape.
- **Initial curve.** A 7×7 window (16-px spacing, ±48 px) of stride-4, dense and stride-8 features around the anchor
  feeds an MLP that outputs 10 control points relative to the anchor.
- **Refiner.** Three iterations. Every arm in the batch is processed at once, and every iteration does the same
  steps:
  1. Sample 211 channels (stride-4 features, the 19 dense channels, stride-8 features) at 32 points on the current
     spline, together with each point's coordinates and arc fraction.
  2. Run a 1-D conv stack along the arm: 4 layers, width 128, kernel 5, dilations 1/2/4/1.
  3. Run one self-attention layer across the arms of the crop. This lets duplicates see each other, as DETR's
     self-attention does.
  4. Predict per-point offsets (capped at ±8 px per iteration) and project them onto the control points by least
     squares, so the curve stays a smooth spline.
  5. Predict a shift of the base and of the tip along the tangent, and the arm's score.

  The refiner has 3.9 M params. It is sequential across 3 iterations only (the GRU takes 17-128 steps per arm), and
  each iteration is one batched tensor operation.
- **Losses.** Dense losses as above, plus:
  - **Proposals in training.**
    - GT anchors jittered by about 2 px: every GT arm always has one, which gives teacher-free supervision of the
      refiner from step 1.
    - Predicted top-K peaks, matched one-to-one to GT by Hungarian on the iteration-0 Chamfer, within 12 px.
    - Unmatched peaks are negatives: score target 0 and no geometry loss.
  - **Curve loss on every iteration** (weights 0.5, 0.75, 1): symmetric Chamfer between 64 points on the predicted
    spline and the GT. Add L1 on the base and tip points, with the base weight doubled because of the 3-px base
    offset. Add a small spacing-uniformity term so the spline parameterisation cannot collapse.
  - **Score.** Quality-focal BCE with target exp(−Chamfer / 4 px) for the one-to-one matched proposals, 0 for
    duplicates and negatives. The cross-arm attention is what lets the model learn to give a duplicate a low score.
- **Instances and de-duplication.** One heatmap peak per arm, by construction of the target (mid-points almost never
  collide, §2). The score is trained one-to-one. At inference a vectorised 7-px Chamfer NMS runs over at most 48
  curves on the GPU. If packed parallel arms suffer, the stage-1 learned pair classifier can be retrained on this
  model's outputs.
- **How the dense maps refine geometry.**
  - The refiner reads support, centreline, dx/dy direction, progress and base/tip heat at every point in every
    iteration, so the dense representation steers every update.
  - The end shifts replace EndFix, with the base and tip heat read at the ends. EndFix gave +0.0044 F1@4 and +0.0095
    F1@2.
  - Progress gives the refiner a built-in check that the arc position matches. The dense losses make the shared
    trunk learn tips, smooth centrelines and touching-arm separation, which is what our dense maps do well.
- **Cost.**
  - C-T: 32.3 M params, 59.5 GFLOPs, network ~185-210 crops/s.
  - C-Y: 13.2 M params, 35.0 GFLOPs (at 640 px, YOLO's 1.25× pixel scale), network ~245-305 crops/s.
  - Training is one parallel pass, roughly 3× the forward cost, with no second stage. From Hydra's measured rate
    (786 k samples in 23.6 GPU-h) scaled by the measured network speed ratio (C-T about 2.5×, C-Y about 3.5× faster
    than Hydra-B): C-T about 3 min per epoch of 4,062 crops, so 80 epochs ≈ 4 h. C-Y about 2 min per epoch, so
    80 epochs ≈ 2.7 h.
  - These are estimates. The data loader that renders the dense targets on the CPU may be the real limit, so measure
    it first, and precompute the unaugmented targets and augment on the GPU if needed.
- **Risks.**
  1. A learned anchor head may still miss the shortest arms (< 40 px). The support evidence (§2) suggests the body is
     visible, but a small model can be weaker than Hydra. Mitigations: add tip peaks to the proposal pool; use a
     border pad (YOLO's 64-px grey border gave +0.011).
  2. The initial regression for long or curled arms (p90 length 159 px) may start far off. The refiner must recover
     from that, or DLC's 15-25 px tip drift reappears. Watch per-iteration Chamfer; add a 4th iteration or a wider
     window if iteration 0 is poor.
  3. The smaller backbone may give weaker dense maps, especially tip heat, and downstream consumers depend on the
     landmarks and embedding. Mitigations: C-S, or distillation from the published Hydra's dense outputs on train
     crops.
  4. Overfitting on 4,062 crops (Hydra reaches F1 0.949 on train1000 vs 0.80 on val). Mitigations: rotation ±180°,
     scale and photometric augmentation; choose the score threshold on val only.
  5. Score calibration (see the one-shot study). Watch the val score histograms every epoch.

### Why C over A and B

- **C fixes our measured errors directly.**
  - Missing tip seeds: anchors sit on the arm's body, where the support is visible.
  - Duplicates: the score is trained one-to-one and the arms see each other.
  - The base: an explicit, weighted end loss and a learned end shift.

  It keeps what we do well: the dense maps and smooth, full-length curves.
- **C trains like a detector.** Supervision is teacher-free from the first step through the jittered GT anchors, so
  it should converge in YOLO-like epochs. A needs DETR's long schedules. B relies on the YOLO assigner, whose small-arm
  weakness is the one we most want to fix.
- **C is the cheapest to make exactly YOLO's size** (C-Y: 13.2 M, 35 GFLOPs). It also degrades gracefully. Its
  proposal stage and its refiner can each be evaluated alone (oracle anchors vs predicted), so a failure points to
  its own cause, which is what hill-climbing needs.

## 4. Staged plan

**Stage 0: does a parallel head replace the GRU on the same features? (≤ 2 GPU-h)**
- Freeze the published Hydra and run it in inference mode on each augmented train batch, as the tracer's training
  did. Train only the C head on Hydra's FPN features and 18 channels: anchor heatmap head + refiner, about 4-5 M params.
- Hydra's forward pass at ~75 crops/s puts an epoch at about 1-1.5 min, so 40 epochs is about 1 h.
- Score on val in the harness with the same Hydra:
  - against the published decode (0.8015 / 0.5853);
  - against the stage-1 chain (0.8201 / 0.6080);
  - with oracle GT anchors (the refiner's ceiling).
- **Go if F1@8 ≥ 0.80 with no post-hoc lenses.** That shows the parallel head matches the tracer's arm decisions and
  geometry. Look at whether the no-tip arms (tip heat < 0.1, now 22.5% recall) improve.

**Stage 1: the single small network (≈ 1 GPU-day, the decisive experiment)**
- C-T: DINOv3 ConvNeXt-T init, all dense heads and the C head trained jointly (new heads randomly initialised). 80 epochs, batch 16,
  AdamW (lr 1e-4 heads, backbone 1e-5 with layer decay 0.7, as in Hydra), bf16, rotation ±180°, scale ±15%,
  photometric augmentation. About 4-6 h.
- C-Y: the same recipe on the YOLO26s trunk (e012 weights), 640 px input. About 3-4 h.
- Selection: last epoch, or the best val F1@8 among 3-4 snapshots. Score threshold and NMS radius chosen on val.

**Evaluation (both stages, same as the baselines)**
- A `predictor.py` with the common interface (`Predictor(device, **config).predict(list of uint8 512² RGB)` → per crop
  a list of base→tip polylines). Evaluate the spline at 2-px spacing so the scorer sees the smooth curve.
- `harness/run_predictor.py` on val, then `harness/score.py` (F1@8) and `hc.score(preds, (2, 4, 8))`.
- `harness/run_predictor.py --bench` (batch 1-32) interleaved with the YOLO26s-pose base predictor on the same GPU,
  two repeats each. Then `harness/complexity.py` for params and GFLOPs.
- Paired group bootstrap against YOLO (stage-1 `boot.py`) to see whether a difference exceeds noise (about ±0.002 F1
  from GPU noise, CI half-width about 0.01).
- Diagnostics:
  - duplicates per 100 predictions (target ≤ 1.7, against our 6.1);
  - base offset (target < 1 px, against our 3.0);
  - recall on arms < 40 px and on no-tip arms;
  - landmark error against the published Hydra (downstream fields).

**Go / no-go after stage 1**
- **Works:** val F1@8 ≥ 0.80 and F1@4 ≥ 0.60 (at or above YOLO26s-pose base at 0.799 / 0.596) at ≥ 76 crops/s end to
  end. From there, hill-climb in 3-6 h steps.
- **Stretch:** match the stage-1 chain (0.820 / 0.608) without the lenses.
- **C-T works, C-Y does not:** the dense-feature quality of DINOv3 matters. Keep T, or try S (54 M, still 1.7×
  smaller than Hydra).
- **Neither works but stage 0 did:** the backbone shrink is the problem, not the head. Try distilling the published
  Hydra's dense maps into the student.
- **Stage 0 fails:** look at the oracle-anchor result.
  - Good with oracle anchors: the proposals are the problem. Add tip peaks, or try B's assignment.
  - Poor with oracle anchors: the refiner is the problem. Add iterations, a wider window, or A's cross-attention.

**First hill-climb axes after a go:**
- anchor arc fraction (0.35 / 0.5 / 0.65);
- proposal pool (anchors, plus tips);
- refiner iterations (2 / 3 / 4) and points (32 / 48);
- control points (8 / 10 / 12);
- base loss weight;
- input scale (512 vs 640) and border pad;
- dense-loss weights;
- distillation on or off.

## 5. Notes on speed in the harness

- YOLO's 76 crops/s is end to end. Its network alone runs 4-5× faster here, so the extra time is Ultralytics' pre- and
  post-processing.
- For C, the whole decode is GPU tensor work inside `forward`: peak top-K, refiner, spline evaluation, score threshold
  and a batched Chamfer NMS over at most 48 curves. Only the final polylines are copied to the host.
- Keep the input resize on the GPU as well. Use fp16 autocast and channels_last, and consider CUDA graphs: the
  proposal count is fixed, so shapes are static. Our optimised package already uses CUDA graphs for Hydra.
- With that, the end-to-end rate should be a large fraction of the 185-305 crops/s network rate. This is to be
  measured, not assumed.

## 6. Scope note

This is a new method, not the published pipeline. Per the 2026-10-15 and 2026-11 project decisions, the current
manuscript reports the published Hydra + GRU tracer, and the one-shot decoder stays out of it. Fused-model results
belong to a follow-up unless the user decides otherwise.
