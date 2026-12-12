# DLC ledger (DeepLabCut 3.0.2, PyTorch engine, multi-animal bottom-up + PAF)

Environment (pod pose-c): `/workspace/pb/methods/dlc/venv` (uv, Python 3.11), torch 2.7.1+cu128,
torchvision 0.22.1, deeplabcut 3.0.2 (timm 1.0.31, tables 3.11.1). Scoring: `harness/score.py` run with the
venv's python (the pod's system python3 lacks scipy, which core_snapshot's decode.py imports).

Task encoding: each annotated arm = one DLC individual (`arm00..arm27`, 28 slots = max arms in train),
identity off, K bodyparts `p0` (base) .. `p{K-1}` (tip) sampled at equal arc length along `arms_raw`.
Project + `CollectedData_pb.h5` built by `code/make_project.py`; shuffle uses trainIndices = all 4,062 train
crops, testIndices = the 478 val crops (DLC's internal eval is disabled; our scorer on val is the metric).
Predictions: each assembled individual -> keypoints with score >= pthr, >= min_kpts of them, joined base->tip
(optional Chaikin smoothing, optional duplicate removal). Post-processing chosen by grid search on val
(`code/evaluate.py --grid`).

Engineering note: DLC 3.0.2 builds heatmap/PAF targets with per-keypoint numpy loops in the training process
(~0.55 s per batch of 8 with ~20 arms), starving the GPU. `code/fast_targets.py` replaces both generators with
GPU-vectorised versions; `code/test_fast_targets.py` verified identical targets on real batches (max diff 5e-6).

## Round 1 (2026-11-17/18)

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| smoke_k8_r50_e1 | resnet_50 (stride-4 DLCRNet head), K=8, chain+skip-1 PAF graph, 1 epoch | 0.076 / 0.042 / 0.054 / 0.065 | pipeline works end-to-end; undertrained |
| r1_k8_r50 e5 | main run (shuffle 2): resnet_50, K=8 base->tip, graph chain2, rot 180, scale 0.75-1.25, full 512 crops, plateau r10 / PAF width 10 (DLC defaults 17 / 20), nms 3, AdamW 5e-4, drop x0.2 at 28, x0.1 at 36, 40 ep, batch 8 | 0.684 / 0.401 / 0.505 / 0.455 | keep training |
| r1_k8_r50 e10 | same | 0.714 / 0.486 / 0.578 / 0.536 | |
| r1_k8_r50 e15 | same | 0.762 / 0.498 / 0.602 / 0.542 | |
| r1_k8_r50 e20 | same | 0.718 / 0.517 / 0.601 / 0.555 | flat at lr 5e-4 |
| **r1_k8_r50 e30** | same, after lr drop at 28 | **0.787 / 0.566 / 0.658 / 0.591** (3-7: 0.548, 8-12: 0.635, 13+: 0.737; Chamfer 3.54 px) | **best**; run continues to 40 |
| r1_k8_dlcr | dlcrnet_stride16_ms5, K=8, DLC default lr 1e-4 | not evaluated | stopped at epoch 6 to free GPU share |
| r1_k8f15_r50 e5 | first bodypart at 15% of arc length (off the crowded disc), base restored by centre extension | 0.656 / 0.404 / 0.500 / 0.460 | no gain vs 0.505 at same epoch; stopped |
| r1_k8_r50_t17 e5 | DLC default targets (plateau 17, PAF width 20) | 0.623 / 0.384 / 0.475 / 0.476 | worse, mainly 13+ arms (0.48 vs 0.57); stopped |
| r1_k8_r50_t7_long | shuffle 6: narrower targets (plateau 7, PAF width 7), 100 epochs (drops at 70, 90), bf16 autocast, snapshots every 10 | e10: 0.750 / 0.452 / 0.564 / 0.497 (vs 0.578 for r10 at e10) | narrower not better so far; keep running for the long schedule, collect next round |

Post-processing/assembly findings (on e5-e15 snapshots): Assembler max_overlap 0.95/1.0, min_n_links 1, greedy,
min_affinity 0/0.01 change nothing or hurt; min_affinity 0.2 collapses recall. Peak smoothing sigma 0.5 recovers
many more heatmap peaks (p0 0.15 -> 0.38 per arm) but F1 does not rise. nms_radius must be odd (2 crashes DLC's
max-pool NMS). The grid picks: keep low-score keypoints (pthr 0.02-0.2), drop arms with mean score < 0.3-0.4,
Chaikin x2, base extension towards the median detected base (ring 8 px). Each gives +0.005-0.01.

Diagnosis: the main error is under-detection: ~6.8 arms per crop predicted vs 10.0 annotated; mid-arm keypoints
(p2-p5, points at fixed arc fractions, visually ambiguous along the arm) give only 0.64-0.77 heatmap peaks per
arm at score 0.25, tips 0.89; neighbouring bases are ~7 px apart (median) so p0 peaks merge. Matched arms are
accurate (median Chamfer 3.5 px, tip error 3.3 px, base error ~13 px).

At the end of round 1, two runs were still going in tmux on pose-c: `r1_k8_r50` (to epoch 40) and `r1_k8_r50_t7_long`;
both were collected in round 2.

Next-round ideas: evaluate r1_k8_r50 e35/e40 and the long run; longer training at r10/w10 (DLC default is 200
epochs); K=5 or K=12; full PAF graph (DLC default) vs chain2; top-down (DLC detector + top_down_resnet_50 per arm)
and BUCTD/CTD (`ctd_prenet_rtmpose_m` with `ctd_conditions=(2, snapshot)`) to fix assembly/under-detection;
test-time augmentation (rotations) with union + dedupe to lift recall.

## Round 2 (2026-11-18, 10:15-13:45 UTC)

The A40 was shared by up to 6 jobs this round. Epochs that took 5 min in round 1 took 13-38 min, so runs from
scratch were not possible; this round relied on inference changes and on fine-tuning the round-1 weights.

Failure analysis (r1_k8_r50 e030, `code/fn_causes.py`, `code/fn_by_attr.py`, `code/nearmiss.py`):
- Of the 2,086 missed arms, 62% have fewer than 3 assembled keypoints within 5 px (not detected), 16% are split
  across assemblies, 15% sit in an assembly that also covers another arm, and 7% are partial or filtered out.
- Recall depends on arm length: 0.21 for arms under 40 px, 0.44 for 40-80 px, 0.64-0.67 for 80-200 px.
  Short arms (29% of GT) are the weak spot.
- Near misses (Chamfer 8-16 px, 974 arms) are not just base errors. About half of every third of the GT arm
  is uncovered, and the prediction is ~12 px from the GT on average, so these are mostly mixed or offset assemblies.
- Viz: on many crops, keypoints lie along arms but are never assembled into an arm.

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| r1_k8_r50 e035 | round-1 main run, epoch 35 | 0.781 / 0.576 / 0.663 / 0.599 | |
| r1_k8_r50 e040 | final epoch (lr 1e-5) | 0.772 / 0.587 / 0.667 / 0.613 | best at 1x scale |
| r1_k8_r50_t7_long e020 | plateau 7 / PAF width 7, 100-epoch schedule, epoch 20 | 0.769 / 0.492 / 0.600 / 0.528 | same as radius 10 at e20 (0.601); **stopped** (needed ~9 h more on the shared GPU) |
| r2_tta_d4_e030 | 8-way dihedral TTA: heatmaps, locref and PAF vectors mapped back and averaged before DLC peak finding (`predictor.py tta=d4`, unit test `test_tta.py`) | 0.787 / 0.562 / 0.656 / 0.601 | no gain over 0.658, costs 8x; dropped |
| r2_ctd_m | BUCTD: `ctd_prenet_rtmpose_m` (one 256x256 crop per arm, conditions from the BU model), shuffle 7 | not evaluated | **aborted**: 46,569 arm instances per epoch and a starved data loader (7% GPU, ~6 s per batch of 32, ~2.4 h per epoch); DLC's CTD `create_dataset` also takes >15 min. `code/ctd_predictor.py` is written but untested |
| r2_k8_r50_s768 | from scratch, crops resized to 768, 640 crop sampling, targets 15 px | not evaluated | aborted after 1 epoch (~38 min per epoch) |
| r2_k8_r50_full | from scratch, full PAF graph (DLC default) | not evaluated | aborted after 1 epoch (~25 min per epoch) |
| r2_s125_e040 | e040 run on crops upscaled x1.25 (`predictor.py scale`); training scale aug was 0.75-1.25 | 0.772 / 0.597 / 0.674 / 0.609 (13+: 0.767) | +0.007, helps crops with many short arms |
| r2_s1375_e040 / r2_s150_e040 | x1.375 / x1.5 | 0.667 / 0.633 | beyond the training scale range; crops with 3-7 arms (large stars) get worse |
| r2_multiscale_e040 | x1.0 + x1.25: per-crop scale choice by predicted arm length, or union + Chamfer NMS + score threshold (`combine_scales.py`) | best 0.674 (choice), 0.671 (union) | no gain; dropped |
| r2_ft768 (shuffle 8) | e040 weights fine-tuned on 768-px crops (640 crops, targets 15 px). DLC resume restored the final lr 1e-5 (asked for 1e-4) | e044 x1.5: 0.658; e044 x1.25: 0.675; e046 x1.25: 0.784 / 0.596 / 0.677 / 0.615 | small gain, mostly from the extra low-lr epochs |
| r2_ft512 (shuffle 9, control) | e040 weights trained further at 512 px, same settings, lr 1e-5 | e044 x1.0: 0.672; e048 x1.0: 0.673; e044 x1.25: 0.670; **e048 x1.25: 0.769 / 0.608 / 0.679 / 0.610** (3-7: 0.548, 8-12: 0.650, 13+: 0.777; Chamfer 3.36) | **best**; harness run_predictor + score.py reproduce F1 0.6792 |

Late checks: r2_ft512 e050 x1.25 0.673 / gmF1 0.607; r2_ft768 e048 x1.25 0.672 / 0.608. Both are below e048/e046, so the
snapshot-to-snapshot spread at lr 1e-5 is about +-0.005, and the e048 best (0.679) is partly a lucky pick.

Conclusions: more low-lr epochs give roughly +0.005-0.01 over e040, within the noise above. Inference at x1.25 adds ~+0.005-0.007. The
768 fine-tune is not clearly better than the 512 control at x1.25. Narrower targets, TTA and multi-scale merging
do not help. The ceiling of this encoding is still under-detection of short arms and wrong grouping near the disc.
CTD was meant to fix the grouping but cannot train here: its data pipeline is too slow on this pod.

Still running at the end of round 2 (pose-c tmux): `r2_ft512` (shuffle 9, to epoch 52) and `r2_ft768` (shuffle 8,
to epoch 52), snapshots every 2 epochs. Next round: evaluate their last snapshots at x1.0/x1.25 with
`evaluate.py --grid` (the default 24-setting grid; `--grid-full` gives the round-1 grid). For the
freeze, pick between e048/e050/e052 with care, because the spread between them is noise-sized.

Next ideas:
1. A long from-scratch run with training scale aug shifted up (e.g. 1.0-1.6) and inference at x1.25-1.4, once the
   GPU is less contended.
2. Fix CTD throughput: profile DLC's COND_TOP_DOWN dataset `__getitem__`. Options: cache decoded images,
   subsample instances per epoch, or fewer workers with persistent workers. Then train `ctd_prenet_rtmpose_m`
   (or hrnet_w32) conditioned on r2 best.
3. Full PAF graph or K=6, fine-tuned from the e040 backbone (new PAF head) instead of from scratch.
4. hrnet_w32 bottom-up (stride 4 high-res branch) for short arms and the crowded disc.

## Round 3 (2026-11-18, 13:25-16:50 UTC)

Collected: r2_ft512 e052 x1.25 = 0.767 / 0.602 / 0.675 / 0.606, below e048 (0.679) and e050 (0.673); confirms the
+-0.005 snapshot noise at lr 1e-5. r2_ft768 stopped at epoch 50 (gains were noise-sized).

Failure look (r2 best, `best_preds.json` vs arms_gt): the 3-7-arm group (F1 0.548, P 0.62) is mostly hard
images: blurry upscaled grey night-camera crops, stars against tank walls, letterboxed frames with the star at the
edge. Only 9 of its 137 crops have ignore polygons (18 of 256 FPs), so neighbouring stars are not the cause.
Tuning the PAF decoder will not fix these; a stronger model or a different grouping might.

**Pod finding: pose-c has a CPU quota of 7.65 cores** (`/sys/fs/cgroup/cpu.max` = 765000/100000; throttled in 60% of
periods), shared by every job on the pod, although `nproc` says 96. The GPU sat at ~25% utilisation. This, not the
GPU, made rounds 2-3 slow (and starved CTD's data loader). My `evaluate.py --grid` used a 40-process pool and stole
CPU from training; it now defaults to 4 processes and big grids run locally from `raw.pkl`
(`code/dekr_raw_local.sh`: inference on the pod, grid on local cores 16-27 with `PB_ROOT=<B>`, pytorch-cu124 env on CPU).

New hypotheses, both from scratch with ImageNet HRNet-W32 (40 epochs, lr 5e-4, drops at 28/36, same aug as r1):
- r3_dekr_w32 (shuffle 10): DLC's DEKR (`dekr_w32`): each arm is regressed from its centre (mean of its 8
  keypoints, mid-arm, so centres of neighbouring arms are far apart). No PAF grouping near the crowded disc.
- r3_hrnet_w32 (shuffle 11): DLC bottom-up `hrnet_w32` + PAF (chain2 graph, plateau 10 / PAF width 10, nms 3):
  high-resolution branch, output stride 2, aimed at short arms.

Engineering: DLC 3.0.2's DEKRGenerator fills targets pixel by pixel in Python (0.45-0.57 s per batch of 8,
~4 min of a ~13 min epoch). `code/fast_targets.py` now also patches it, keeping the person/keypoint loop order
(its overwrite rules depend on it) and vectorising the pixel loops: identical targets on 4 real batches
(`code/test_fast_dekr.py`: max diff 1.8e-7 heatmap, 0 elsewhere), ~0.1 s per batch. The first DEKR launch
(slow targets) was restarted after ~2.5 epochs with the patch.

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| r3_hrnet_w32 e004 | bottom-up hrnet_w32 + PAF, epoch 4 | 0.047 / 0.071 / 0.057 / 0.079 | keypoints lie on arms (median 3.4 px) but assemblies mix arms (purity 0.55 vs 0.86 for r50); 13 min/epoch, 14.7 GB (over my 22 GB share with DEKR); **stopped** |
| r3_dekr_w32 e004, DLC defaults | DEKR, pos_dist_thresh 17, pose NMS on | 0.887 / 0.437 / 0.585 / 0.511 | r50 PAF at epoch 5 was 0.505: DEKR learns faster |
| e004 inference sweep | pose NMS on/off x score type (combined/centre) x heatmap snapping (use_heatmap, absorb 75 cells) | best: NMS off, combined, no snapping 0.839 / 0.507 / 0.632 / 0.553 | DLC's pose NMS suppresses a pose if ANY joint is within 0.05*diag of a stronger pose's joint (count compared with the 0.05 threshold), which removes neighbouring arms that share a base. Turned off; the grid's Chamfer dedupe replaces it. Snapping at 75 cells (300 px) pulls points onto other arms (F1 0.19) |
| e004 pool3 | centre peaks found with a 3x3 max-pool instead of DLC's hard-coded 5x5 (`predictor.py dekr_pool`) | 0.833 / 0.521 / 0.641 / 0.557 | +0.008: neighbouring arm centres were merging; keep |
| e004 x1.25 input | | 0.668 / 0.490 / 0.566 / 0.476 | worse (3-7 arms 0.33); dropped |
| r3_dekr_w32 e008 pool3 | | 0.830 / 0.533 / 0.649 / 0.569 (13+: 0.783) | r50 PAF at epoch 10: 0.578. Only 57% of GT arms have any raw candidate within 8 px (arms < 40 px: 21%); 23% have one at 8-16 px; scores are not the limit |
| e008 pool3 + snapping, absorb 1.5 / 3 / 4.5 / 6 cells | | F1 0.645 / 0.657 / 0.648 / 0.639 | small, noisy gain at 3 cells; not adopted yet |
| **r3_dekr_w32_t9 e004** (shuffle 12) | DEKR with pos_dist_thresh 9 (centre sigma 9 px, keypoint sigma 4.5 px, offset region radius 9 px), pool3, NMS off | **0.816 / 0.570 / 0.672 / 0.598** (3-7: 0.503, 8-12: 0.61, 13+: 0.799) | vs 0.641 for the default radius at the same epoch: narrower centres separate crowded arms. Raw candidates within 8 px: 64% (vs 57%), > 16 px: 13% (vs 21%) |
| t9 e004 + snapping absorb 2 / 3 | | F1 0.646 / 0.659 | snapping hurts here; dropped |

Decision: the default-radius DEKR run (shuffle 10) was stopped at epoch 10 and replaced by **r3_dekr_w32_t6**
(shuffle 13, pos_dist_thresh 6) to continue the trend. Both t9 and t6 run 40 epochs (drops at 28/36).

## Round 4 (2026-11-18, 21:05 UTC onwards; the orchestrator calls this "round 2" of a restarted campaign)

Collected: both round-3 DEKR runs had finished 40 epochs (t9 19:37, t6 19:53 UTC). The pod was idle at the start of
the round (later shared with one armseg job, ~11 GB, GPU at 100%).

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| r3_dekr_w32_t9 e028 / e032 / e036 | curve of the t9 run (pool3, NMS off, DEKR grid) | F1 0.744 / 0.776 / 0.782 | both lr drops help; the 5e-4 phase was still rising at e028 |
| **r3_dekr_w32_t9 e040** | final epoch | **0.883 / 0.707 / 0.785 / 0.711** (3-7: 0.663, 8-12: 0.748, 13+: 0.889; Chamfer 2.68 px) | **new best** (was 0.695 at e008) |
| r3_dekr_w32_t6 e040 | pos_dist_thresh 6 | 0.861 / 0.692 / 0.767 / 0.689 | worse than 9; radius 9 kept |
| t9 e040 + DLC snapping (use_heatmap, absorb 2 / 3 / 5 cells) | | F1 0.779 / 0.779 / 0.774 | DLC snaps to integer peak cells; hurts |
| t9 e040 + flip2 / d4 TTA | new DEKR TTA in predictor.py: raw heatmaps and offset vectors (negated / swapped per transform; grid cell g <-> pixel 4g+2 is flip-symmetric so no shift) mapped back and averaged | 0.784 / 0.789 (gmF1 0.699 / 0.700) | d4 +0.003 F1 but -0.011 gmF1 at 8x cost; not adopted |
| t9 e040 + sub-cell heatmap refinement (`refine`: window mean r=2, r=4 + Gaussian prior; nearest-peak snapping of tip / p5-p7, r 3-6 cells) | | F1 0.784-0.785 | neutral: near-miss tips are not near a heatmap peak |
| t9 e040, 50 centre candidates; pool 1 + 80 candidates | | 0.785; 0.778 | the 28-candidate cap is not binding |
| ensemble t9 e040 + t6 e040 (heatmaps/offsets averaged) | | 0.784 | no gain |

Failure look (t9 e040 raw outputs, `dekr_miss.py`, scratch near-miss script): 77% of GT arms have a raw candidate
within 8 px (arms < 40 px: 52%, 80-150 px: 82%), 16.5% one at 8-16 px, 6.5% nothing within 16 px. Near misses (671
arms) have the right base region (11 px) but the tip is 23 px off and the length is wrong either way (pred/GT
length IQR 0.80-1.23 vs 0.92-1.03 for matches); the per-keypoint error grows from 11 px at p0 to 23 px at p7, so
the regressed offsets drift along the arm. Thresholds are not the limit (grid flat; arm_thr 0.1). Inference-side
fixes are exhausted; gains must come from training.

Training this round (pose-c; the GPU was shared with armseg, 6-17 min per epoch depending on load):

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| r4_dekr_t9_ft (shuffle 15) e044 / e048 / e050 | warm restart of t9 e040: lr 1e-4 for epochs 41-47, 1e-5 from 48. DLC restores the snapshot's scheduler on resume (why the round-2 fine-tunes ran at 1e-5); `train.py` skips that with `DLC_FRESH_SCHEDULER=1` (log: lr=0.0001 at epoch 41) | F1 0.784 / 0.778 / 0.781 | no gain over e040; stopped at epoch 50 |
| r4_dekr_w48_t9 (shuffle 14) e012 | DEKR HRNet-W48, t9 recipe | 0.873 / 0.617 / 0.723 / 0.632 | equal to w32 at e012 (0.722, evaluated as reference); capacity is not the limit; **stopped** |
| r4_dekr_w32_t9_off10 (shuffle 16) e004 | offset loss weight 0.1 (default 0.03; offset term ~15% of the loss) | 0.818 / 0.566 / 0.669 / 0.595 | equal to t9 e004 (0.672), same candidate quality; **stopped** |
| t9 e040 at x0.875 / x1.125 / x1.25 input | | F1 0.768 / 0.771 / 0.741 | native scale is best for DEKR |
| r4_dekr_w32_t9_aug (shuffle 17) e004 | t9 recipe + hflip 0.5, covering, hist_eq (elastic_transform dropped: DLC warps keypoints through one 512x512 map per keypoint, 224 per crop, far too slow on 7.65 CPUs) | 0.804 / 0.551 / 0.654 / 0.562 | slightly below t9 e004 (0.672), expected early with heavier aug; **running** |

Still running at the end of round 4 (pose-c tmux, ~5.2 GB each, bf16):
- `r4_aug`: r4_dekr_w32_t9_aug (shuffle 17), 40 epochs, drops at 28/36, snapshots every 4; started 23:07 UTC,
  ~7-10 min per epoch, so done around 04:00-06:00 UTC.
- `r4_e80`: r4_dekr_w32_t9_e80 (shuffle 18), the t9 recipe with an 80-epoch schedule (lr 5e-4 to epoch 60,
  1e-4 to 72, 1e-5 to 80), snapshots every 8; started 23:32 UTC. Hypothesis: the 5e-4 phase was still rising at
  e028 (0.695 at e008 -> 0.744 at e028), and the warm restart showed extra low-lr epochs alone do not help.
Evaluate with `code/dekr_raw_local.sh <shuffle> snapshot-0NN.pt <exp>/eNNN_pool3 '{"apply_pose_nms": false,
"keypoint_score_type": "combined", "use_heatmap": false}' '"dekr_pool": 3'` from B, then log with `code/add_result.py`.

Best after round 4: **r3_dekr_w32_t9_e040_pool3**, val P 0.883 / R 0.707 / F1 0.785 / gmF1 0.711 (target 0.801 / 0.751);
config `configs/r3_dekr_t9_e040_pool3.json`; harness run_predictor + score.py on pose-c reproduce it exactly.

Next ideas: collect aug and e80 runs (and combine their winners); a K=12 or K=6 DEKR (more / fewer regressed points
per arm); decouple DEKR's centre sigma from the offset-regression radius (pos_dist_thresh sets both; small centres
separate crowded short arms, a wider offset region may regress better); top-down/CTD remains blocked by the CPU quota.

## Round 5 (2026-11-18 23:35 UTC onwards; the orchestrator calls this "round 3")

Start: `r4_aug` at epoch 5 (~10 min per epoch), `r4_e80` at epoch 1 (13 min for epoch 1). The A40 is shared with two
or three armseg jobs (GPU 26-31 GB in use, 100% utilisation; CPU quota 7.65 cores).

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| r5_dekr_t9_e040_fuse1 | t9 e040; each pose = centre-heatmap-weighted mean of the poses regressed from the 3x3 cells around its centre peak (`predictor.py dekr_fuse`, mode fuse) | 0.885 / 0.703 / 0.783 / 0.705 | worse than the peak cell alone (0.785) |
| r5_dekr_t9_e040_sel1 | same 3x3 cells, keep the pose with the highest mean keypoint-heatmap value (mode select) | 0.874 / 0.700 / 0.778 / 0.698 | worse; inference-side changes stay exhausted |
| r4_dekr_w32_t9_e80 | 80-epoch schedule | not evaluated | **stopped at epoch 1**: at ~13 min per epoch on the shared pod, 80 epochs need ~17 h, more than the rounds left. Replaced by r5_cmid |

Failure look (t9 e040 best preds): by source, crops from `starseg` with 3-12 arms are the weak spot (F1 0.66-0.70,
recall 0.58-0.59; arm_pit / sleepy_stars 13+ are at 0.91-0.95). They are small juveniles in jars or tanks, often
side-on, with curled and overlapping arms. Recall for 80-150 px arms is 0.62 (3-7 arms) and 0.71 (8-12) vs 0.88 (13+),
so length alone does not explain it. In training, DLC's DEKR centre (mean of the K keypoints) lies more than 8 px off
the arm for 12% of arms (median 2.5 px, p90 8.9 px), i.e. for curled arms the network must place a centre in empty
space.

New run: **r5_dekr_w32_t9_cmid** (shuffle 19, tmux `r5_cmid`, started 23:53 UTC): the t9 recipe exactly (config
identical to shuffle 12 except its path), with the DEKR arm centre at the arc midpoint (mean of p3 and p4, which sit
at equal arc length) instead of the mean of all keypoints (`DLC_CENTER=mid`, patch in `code/fast_targets.py`,
checked by `code/test_center_mid.py`: centre = mean(p3, p4) to 3e-5 px on real augmented samples). Inference is
unchanged (centre heatmap peaks are still the arm proposals).

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| r5_union_dekr_paf | arm-level union: t9 e040 arms + PAF r2_ft512 e048 x1.25 arms >= dd px from every kept arm with score >= st (`code/union_models.py`, grid dd 6-20, st 0.3-0.9) | best 0.883 / 0.707 / 0.7855 | no complementarity; dropped |
| r4_dekr_w32_t9_aug e008 / e012 | hflip, covering, hist_eq | 0.826 / 0.589 / 0.688 / 0.610; 0.840 / 0.624 / 0.716 / 0.641 | level with t9 (e008 0.695 / 0.603, e012 0.722 / 0.638) |
| r5_dekr_w32_t9_cmid e004 / e008 | arc-midpoint centre | 0.806 / 0.586 / 0.679 / 0.597; 0.878 / 0.584 / 0.701 / 0.604 | +0.007 F1 over t9 at both epochs (0.672, 0.695); near the snapshot noise, keep running |

Where recall is lost after the network (t9 e040 raw outputs vs final preds, scratch `sel_loss.py`): matched 70.7%,
best raw candidate 8-16 px 16.4%, > 16 px 6.5%, candidate <= 8 px dropped by score thresholds 3.1% (its mean score
~0.08, at the FP level), candidate <= 8 px kept but matched to a neighbouring GT arm 3.1% (one prediction covering two
overlapping arms). So offset regression (near misses) is the main loss, not selection. Recall by centre-off-arm
distance on val: 0.71-0.74 for < 8 px, 0.66 for 8-16 px, 0.57 for > 16 px (14% of arms are > 8 px), so cmid can fix
at most ~+0.01 recall.

Throughput: a DEKR fwd+bwd at batch 8 takes 1.28 s on the shared A40 (`bench_train.py`), i.e. ~11 min per epoch:
the runs are bound by their share of the GPU, not by the CPU quota (data workers use ~6% CPU each).

New run (01:03 UTC): **r5_dekr_w32_t9_cmid_aug48** (shuffle 20, tmux `r5_ca48`): the candidate final recipe =
t9 + arc-midpoint centre + hflip/covering/hist_eq + a longer lr-5e-4 phase (48 epochs, drops at 36 / 44). Config
identical to shuffle 17 except epochs and milestones. Three changes at once by design (time left); the single-change
runs aug and cmid give the attribution.

| r3_dekr_w32_t9 e016 (reference) / r4_dekr_w32_t9_aug e016 | | 0.860 / 0.636 / 0.731 / 0.657; 0.871 / 0.615 / 0.721 / 0.635 | aug behind t9 at e008 / e012 / e016 by 0.007 / 0.006 / 0.010 F1; keep running to e040 (aug often pays after the lr drops) |

Change of plan (01:10 UTC): with aug behind t9 at three epochs, the combined run was **stopped at epoch 0**
(`r5_dekr_w32_t9_cmid_aug48_stopped`) and relaunched without the extra augmentation as
**r5_dekr_w32_t9_cmid48** (shuffle 20, tmux `r5_c48`): t9 + arc-midpoint centre, 48 epochs, drops at 36 / 44;
config identical to shuffle 19 except epochs and milestones.

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| r3_dekr_w32_t9 e020 (reference) / r4_dekr_w32_t9_aug e020 | | 0.859 / 0.630 / 0.727 / 0.641; 0.879 / 0.634 / 0.736 / 0.653 | aug now +0.009: at lr 5e-4 snapshot noise is ~+-0.01, so aug is undecided until e040 |
| r5_dekr_w32_t9_cmid e012 / e016 | arc-midpoint centre | 0.834 / 0.654 / 0.733 / 0.660; 0.883 / 0.648 / 0.748 / 0.659 | ahead of t9 at all four epochs: +0.007, +0.007, +0.011, +0.016 F1 (t9 e012 0.722, e016 0.731) |
| r3_dekr_w32_t9 e024 (reference) / r4_dekr_w32_t9_aug e024 | | 0.862 / 0.654 / 0.744 / 0.662; 0.877 / 0.646 / 0.744 / 0.670 | aug level with t9 (F1 equal, gmF1 +0.008) |
| r5_dekr_w32_t9_cmid48 e004 | same recipe as cmid to epoch 36 (a replicate up to there) | 0.830 / 0.587 / 0.688 / 0.602 | cmid e004 0.679, t9 e004 0.672: both cmid replicates ahead |

Status at the end of round 5 (~02:30 UTC); all three runs continue in tmux on pose-c (~5.2 GB each, ~9-11 min per epoch):
- `r4_aug` (shuffle 17): epoch ~25/40, expected done ~05:15 UTC. Evaluate e028-e040.
- `r5_cmid` (shuffle 19): epoch ~16/40, expected done ~06:30 UTC. **Most promising**: evaluate e028, e032, e036, e040.
- `r5_c48` (shuffle 20): epoch ~6/48 (drops at 36 / 44), expected done ~09:30 UTC; the candidate final recipe if cmid holds.
Evaluate with `code/dekr_raw_local.sh <shuffle> snapshot-0NN.pt <exp>/eNNN_pool3 '{"apply_pose_nms": false,
"keypoint_score_type": "combined", "use_heatmap": false}' '"dekr_pool": 3'` from B (check the snapshot exists
first: if it does not, the script scores an empty prediction), then `code/add_result.py`.
Reference t9 curve (F1 / gmF1): e004 0.672 / 0.598, e008 0.695 / 0.603, e012 0.722 / 0.638, e016 0.731 / 0.657,
e020 0.727 / 0.641, e024 0.744 / 0.662, e028 0.744 / 0.664, e032 0.776 / 0.702, e036 0.782 / 0.699, e040 0.785 / 0.711.

Best is unchanged: **r3_dekr_w32_t9_e040_pool3**, val P 0.883 / R 0.707 / F1 0.785 / gmF1 0.711.

Next ideas: if cmid e040 beats t9 e040, the freeze candidate is cmid (or cmid48 at e048) with the t9 predictor config
(the predictor needs no change: centres only change the training targets); if aug e040 also helps, a cmid + aug run
(no time left for one from scratch unless it starts by round 6's start: ~6.5 h for 40 epochs). Also: an ensemble of
cmid + t9 e040 (raw maps averaged, `predictor.py ensemble`) and the K=6 / K=12 DEKR variants.

## Round 6 (2026-11-19 02:33 UTC onwards; the orchestrator calls this "round 4")

Start: `r4_aug` at epoch 24/40, `r5_cmid` at epoch 17/40, `r5_c48` at epoch 7/48; A40 shared with two to three armseg
jobs (GPU 100%, ~9-11 min per epoch for each of my runs).

Failure look (t9 e040 best preds, scratch `worst.py` / `bysize.py`): the zero-recall crops are tiny stars in
letterboxed tank views (star extent < 160 px of 512; 6 crops, 72 arms) and blurry IR side views; the next tier are
juveniles with curled, translucent arms where the regressed arm runs straight across a curl. Recall by star extent
(bbox of GT arms): < 160 px 0.14, 200-230 px 0.55, 230-260 px 0.68-0.73, 320-400 px 0.81. Per-crop check of the
round-4 global rescales: x1.25 lifts the < 160 px crops (0.14 -> 0.24) but lowers 200-245 px crops (0.55 -> 0.47,
0.68 -> 0.60), so size is not what makes those crops hard; an adaptive two-pass zoom could gain at most ~72 arms
(1.5% of GT). Not pursued.

Decision (02:40 UTC): **stopped `r5_c48`** (shuffle 20, cmid with 48 epochs) at epoch 7 (snapshot-008 kept, not
evaluated). Up to epoch 36 it only replicates cmid, and the t9 curve was flat at lr 5e-4 from e016 to e028 (0.731 ->
0.744), so a longer 5e-4 phase is a weak hypothesis; stopping it speeds the other runs.

New run (02:47 UTC): **r6_dekr_w32_t9_cmid_aug** (shuffle 21, tmux `r6_ca`): config copied from shuffle 17 (t9 + hflip
0.5, covering, hist_eq, 40 epochs, drops 28/36) and trained with `DLC_CENTER=mid` (arc-midpoint centre). Combines the
two single-change runs and gives a different ensemble member.

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| r5_dekr_w32_t9_cmid e020 / e024 | arc-midpoint centre | 0.866 / 0.643 / 0.738 / 0.655; 0.869 / 0.642 / 0.738 / 0.653 | vs t9 e020 0.727, e024 0.744: +0.011 then -0.006; the lead over t9 (+0.007, +0.007, +0.011, +0.016, +0.011, -0.006 at e004-e024) is about the size of the lr-5e-4 snapshot noise |
| r4_dekr_w32_t9_aug e028 / e032 | hflip, covering, hist_eq | 0.890 / 0.633 / 0.740 / 0.650; 0.883 / 0.699 / 0.780 / 0.710 | vs t9 e028 0.744 / 0.664, e032 0.776 / 0.702 |
| r6_ens_t9e040_ft044 | ensemble (raw maps averaged) of t9 e040 and the warm-restart e044 | 0.883 / 0.708 / 0.786 / 0.705 | +0.001 F1, -0.006 gmF1: members too correlated; not adopted |
| r5_dekr_w32_t9_cmid e028 / e032 | arc-midpoint centre | 0.835 / 0.693 / 0.757 / 0.686; 0.897 / 0.696 / 0.783 / 0.698 | vs t9 e028 0.744 / 0.664 (+0.013), e032 0.776 / 0.702 (+0.007 F1, -0.004 gmF1) |
| r6_dekr_w32_t9_cmid_aug e008 / e012 | cmid + hflip/covering/hist_eq | 0.805 / 0.606 / 0.691 / 0.606; 0.839 / 0.644 / 0.728 / 0.639 | vs t9 0.695 / 0.722, cmid 0.701 / 0.733, aug 0.688 / 0.716: between them |
| r4_dekr_w32_t9_aug e036 / **e040** | hflip, covering, hist_eq (final) | 0.891 / 0.691 / 0.778 / 0.700; **0.883 / 0.701 / 0.782 / 0.705** | vs t9 e036 0.782 / 0.699, e040 0.785 / 0.711: augmentation gives nothing alone (-0.004 F1 at e040); not adopted as a single model |
| r6_ens_t9e040_aug036 | ensemble t9 e040 + aug e036 | 0.873 / 0.715 / 0.786 / 0.714 | = best member |
| **r6_ens_t9e040_aug040** | ensemble (raw heatmaps and offsets averaged) of two independent runs: t9 e040 + aug e040 | **0.870 / 0.719 / 0.7875 / 0.7154** (3-7: 0.663, 8-12: 0.752, 13+: 0.890; Chamfer 2.65 px) | **new best**, +0.002 F1 / +0.005 gmF1 over t9 alone, at 2x inference cost (predict 70.5 s vs 32.5 s for 478 crops on the shared A40). Config `configs/r6_ens_t9_aug_e040_pool3.json` (postproc grid chose arm_thr 0); harness run_predictor.py on pose-c + score.py reproduce F1 0.7875 / gmF1 0.7154 exactly. Note: the pod's system python3 now lacks scipy (core_snapshot imports it), so I scored the harness preds locally |

Ensembling lesson: two independent DEKR runs with the same targets give about +0.002 F1; the members make the same
mistakes (the near-miss arms are systematic, not noise), so ensembles will not close the 0.014 gap to 0.801.

New run (05:15 UTC, when aug finished): **r6_dekr_w32_t9_cmid_off30d2** (shuffle 22, tmux `r6_off`): cmid recipe
(shuffle 19 config) with a wider, dilated DEKR offset head: `offset_config.channels [480, 240, 8]`,
`num_offset_per_kpt` 30 (default 15), `dilation_rate` 2 (default 1); 29.6 M parameters; model build checked on CPU.
Hypothesis: the near misses are long-range offset regression errors that grow from base to tip (11 px at p0 to 23 px
at p7); the per-keypoint offset branches have 15 channels and dilation 1, so more channels and a larger receptive
field in the regression head may regress far keypoints better (HRNet-W48 did not help, so the backbone is not it).
| **r5_dekr_w32_t9_cmid e036** | arc-midpoint centre, epoch 36 (first epoch at lr 1e-5) | **0.889 / 0.709 / 0.7886 / 0.7122** (3-7: 0.678, 8-12: 0.748, 13+: 0.889; Chamfer 2.63 px) | **new best (single model)**: above t9 e036 (0.782) and t9 e040 (0.785), and above the ensemble on F1 (gmF1 0.712 vs 0.715) at 1x cost. Config `configs/r6_cmid_e036_pool3.json`; harness run_predictor.py on pose-c + score.py reproduce it exactly (predict 32.5 s) |

cmid vs t9 at matching epochs (F1): +0.007, +0.007, +0.011, +0.016, +0.011, -0.006, +0.013, +0.007, +0.007 (e004-e036):
8 of 9 ahead, mean +0.008. The arc-midpoint centre is a real, small gain. gmF1 is level (3-7 arms up, 8-12 level).

Status at the end of round 6 (~05:50 UTC); in tmux on pose-c (~5.5 GB each, ~10 min per epoch, GPU shared with armseg):
- `r5_cmid` (shuffle 19): epoch ~37/40, done ~06:30 UTC. Evaluate e040 (`dekr_raw_local.sh 19 snapshot-040.pt
  r5_dekr_w32_t9_cmid/e040_pool3 ...`); if above e036, make a config like `configs/r6_cmid_e036_pool3.json`, verify with
  run_predictor, update best.json. Then try ensembles of cmid e040 + t9 e040 and/or + cmid_aug (raw maps averaged;
  `"ensemble": [{"shuffle": N, "snapshot": "snapshot-040.pt"}]` as the extra field).
- `r6_ca` = r6_dekr_w32_t9_cmid_aug (shuffle 21): epoch ~16/40, done ~10:00 UTC.
- `r6_off` = r6_dekr_w32_t9_cmid_off30d2 (shuffle 22): epoch ~2/40 (epoch 1 took ~20 min incl. start-up, then ~10
  min), done ~12:30 UTC. Compare with the cmid curve at e004 0.679, e008 0.701, e012 0.733, e016 0.748, e020 0.738,
  e024 0.738, e028 0.757, e032 0.783, e036 0.789. Stop it early if it trails cmid by > 0.01 at three snapshots.
The stopped `r5_c48` (shuffle 20) has snapshots e004/e008 only; not evaluated.

Best after round 6: **r5_dekr_w32_t9_cmid_e036_pool3**, val P 0.889 / R 0.709 / F1 0.7886 / gmF1 0.7122
(target 0.801 / 0.751). Alternative: ensemble t9 e040 + aug e040, F1 0.7875 / gmF1 0.7154 (2x cost).

Next ideas: cmid e040; cmid-based ensembles (cmid + cmid_aug share the centre definition); the offset-head run; if
both fail, freeze cmid (single model) as the DLC baseline: training-side changes now give < 0.01 each and the
remaining near-miss arms are systematic (ensembles do not fix them).

## Round 7 (2026-11-19 05:48 UTC onwards; the orchestrator calls this "round 5")

Start: `r5_cmid` at epoch 38/40, `r6_ca` (cmid + aug, shuffle 21) at epoch 18/40, `r6_off` (cmid + wide offset head,
shuffle 22) at epoch 3/40; pose-c CPU quota fully used (100% of periods throttled), GPU 100%.

Encoding check (scratch `oracle_k.py`): the GT arms themselves, reduced to K equal-arc points + Chaikin x2, match
their arms_gt at recall 1.000 for every K from 5 to 16 (median Chamfer 0.47 px at K=8, p90 0.80 px). K is not a limit,
so no K=6 / K=12 runs.

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| r6_dekr_w32_t9_cmid_aug e016 | cmid + hflip/covering/hist_eq | 0.833 / 0.659 / 0.736 / 0.661 | cmid e016 0.748, t9 0.731, aug 0.721: in between, as at e008/e012 |
| r6_dekr_w32_t9_cmid_off30d2 e004 | cmid + wider dilated offset head | 0.830 / 0.572 / 0.677 / 0.593 | level with cmid e004 (0.679) |
| **r5_dekr_w32_t9_cmid e040** | arc-midpoint centre, final epoch | **0.887 / 0.717 / 0.7929 / 0.7164** (3-7: 0.676, 8-12: 0.755, 13+: 0.893; Chamfer 2.63 px) | **new best**: +0.004 F1 / +0.004 gmF1 over e036, +0.008 / +0.006 over t9 e040. Config `configs/r7_cmid_e040_pool3.json` (grid: pthr 0.05, min_kpts 6, arm_thr 0.1, no dedupe); harness run_predictor.py on pose-c (predict 25.3 s / 478 crops) + score.py reproduce it exactly |
| r7_ens_cmid040_t9e040 | ensemble (raw maps averaged) cmid e040 + t9 e040 | 0.899 / 0.707 / 0.792 / 0.708 | below cmid alone; ensembles dropped |

BUCTD again (the orchestrator's top-down / CTD suggestion; round 2 aborted it at ~2.4 h per epoch). Profiling the
CTD dataset (`bench_ctd_data.py`, shuffle 7 = `ctd_prenet_rtmpose_m`): 0.15 s per arm instance, of which 0.12 s is DLC's
GenerativeSampler (PoseFix/BUCTD synthetic condition errors: for every keypoint it builds candidates of all five error
types with nested loops over ~30 source points, then picks one type). Two speed-ups, both checked:
- `code/fast_gensample.py`: draw the error type first and build candidates only for that type (redraw without the type
  if it has none, which gives the same p_t / sum(p available) as DLC's renormalisation); candidate generation unchanged
  but vectorised. `code/test_fast_gensample.py` on 18 real train arms x 60 draws: same distributions (offset from GT
  q10/50/90 1.3/7.5/80 vs 1.4/7.5/76 px, 27.4 vs 26.5% nearer another arm than its own), 0.0115 vs 0.1225 s per call.
- `code/fast_condenc.py`: CondPreNet's condition heatmaps (deltas in a (32, 256, 256, 8) float64 array, cv2 blur per
  image, ~130 MB copied to the GPU per batch, 0.27 s per batch on the throttled CPU) drawn and blurred on the GPU with
  the same kernel and reflect-101 border; `code/test_fast_condenc.py` max difference 5e-5 (of 255).
Training went from 0.8 s to 0.4 s per iteration (batch 32; 1,455 iterations per epoch, ~10 min).

New run: **r7_ctd_m** (shuffle 7, tmux `r7_ctd`, started 06:37 UTC): DLC `ctd_prenet_rtmpose_m` (CondPreNet + CSPNeXt-m
+ RTMCC SimCC head, 256 x 256 crop per arm around its condition + 20 px margin), DLC's CTD defaults (gen_sampling
jitter 0.16 / swap 0.08 / inv 0.03 / miss 0.10, rotation 180, scale 0.8-1.2, motion blur, AdamW, lr 1e-5 warm-up epoch
then 1e-3) except: 10 epochs with drops at 7 and 9 (DLC default 60 with drops at 45 / 55; time), Gaussian noise off
(CPU). Two earlier launches were stopped after < 600 iterations to apply the speed-ups (`r7_ctd_m_e20_stopped`,
`r7_ctd_m_slowenc_stopped`). Inference: `code/ctd_predictor.py` = cmid e040 DEKR arms after its post-processing
(pthr 0.05, >= 6 keypoints, arm score >= 0.1, dedupe 5 px) as conditions, all 8 keypoints visible, then CTD re-predicts
each arm; CTD post-processing grid on val (`code/ctd_raw_local.sh`). Hypothesis: the main loss is near-miss arms
whose regressed tips drift 15-25 px (base right); a local, condition-guided re-prediction of every keypoint in an
arm-centred crop should pull them onto the arm.

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| r6_dekr_w32_t9_cmid_aug e020 / e024 | cmid + aug | 0.837 / 0.655 / 0.735 / 0.654; 0.849 / 0.669 / 0.748 / 0.663 | vs cmid 0.738 / 0.738: level (noise) |
| r6_dekr_w32_t9_cmid_off30d2 e008 | cmid + wide offset head | 0.831 / 0.627 / 0.715 / 0.627 | vs cmid e008 0.701 (+0.014); keep running |
| r7_ctd_m e002 | BUCTD on cmid e040 conditions (`code/ctd_eval.sh`: `ctd_dump.py` on the pod, `ctd_fuse.py` grid locally: CTD only / switch / union) | CTD only 0.837 / 0.676 / 0.748; best rule = conditions alone 0.7926 | CTD after 2 epochs copies its condition and is less precise (median Chamfer on good arms 3.6 vs 2.2 px); conditions 8-12 px off: 7% end <= 8 px. Keep training |

Condition coverage (e002 dump): of the 3,874 conditions, 89% are within 8 px of a GT arm and only 432 are 8+ px off;
recall 0.716 means most missed GT arms have no condition at all after the DEKR post-processing, so CTD on these
conditions can lift recall by at most ~+0.04 even if it fixed every near miss.
| r6_dekr_w32_t9_cmid_off30d2 e012 / e016 | wide offset head | 0.821 / 0.654 / 0.728 / 0.650; 0.818 / 0.679 / 0.742 / 0.671 | vs cmid 0.733 / 0.748: the e008 lead (+0.014) was noise; now -0.005 / -0.006 |
| r6_dekr_w32_t9_cmid_aug e028 / e032 | cmid + aug | 0.887 / 0.653 / 0.752 / 0.659; 0.890 / 0.698 / 0.782 / 0.704 | vs cmid 0.757 / 0.783: level |
| r7_ctd_m e004 / e006 / e008 | BUCTD, CTD poses only | F1 0.778 / 0.789 / 0.790 (P 0.871 / 0.883 / 0.885, R 0.703 / 0.712 / 0.714) | approaches its conditions (0.7926) from below. Best fusion rule at every epoch = conditions alone or a tie (e006 switch 0.7929); keypoint-wise blends of CTD and DEKR poses (w 0.2-0.8) 0.790-0.793 |

BUCTD conclusion: the CTD model learns to reproduce its condition. Of the conditions 8-12 px from a GT arm, only 6-12%
end within 8 px after CTD (e004-e008), and none of those 12+ px off; its own arm score does not separate good from bad
arms (AUC 0.53 vs 0.86 for the DEKR score), so it cannot rescore extra low-score candidates either. DLC's
generative sampler perturbs keypoints independently (jitter / miss / swap per keypoint), while DEKR's near misses
are coherent drifts of the whole arm, so the refiner never learned to undo them. Not adopted; the run finishes
epoch 10 (~08:40 UTC).

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| r7_ctd_m e010 | BUCTD final epoch, CTD only | 0.884 / 0.714 / 0.790 / 0.714 | below its conditions (0.7926); fusion best = conditions. **CTD not adopted** |
| r6_dekr_w32_t9_cmid_off30d2 e020 | wide offset head | 0.827 / 0.681 / 0.747 / 0.667 | vs cmid e020 0.738 (+0.009); lead vs cmid at e004-e020: -0.002, +0.014, -0.005, -0.006, +0.009 (noise-sized); keep running |
| r6_dekr_w32_t9_cmid_aug e036 / e040 | cmid + hflip/covering/hist_eq, final | 0.898 / 0.697 / 0.785 / 0.700; 0.884 / 0.707 / 0.7855 / 0.701 | below cmid e036 / e040 (0.789 / 0.793): augmentation hurts slightly again; not adopted |
| r7_ens_cmid040_cmidaug040 | ensemble cmid e040 + cmid_aug e040 (raw maps averaged) | 0.876 / 0.724 / 0.7926 / 0.7202 | F1 equal to cmid alone, gmF1 +0.004, 2x cost; recorded as an alternative in best.json |

Status at the end of round 7 (~09:00 UTC): only `r6_off` (shuffle 22, wide dilated offset head) is still training
in tmux on pose-c, epoch 23/40 at 08:55 UTC, now the only GPU job of mine (5-8 min per epoch), so done ~10:30-11:15 UTC. Evaluate
e024-e040 with `code/dekr_raw_local.sh 22 snapshot-0NN.pt r6_dekr_w32_t9_cmid_off30d2/eNNN_pool3 '{"apply_pose_nms":
false, "keypoint_score_type": "combined", "use_heatmap": false}' '"dekr_pool": 3'` and compare with cmid e028 0.757,
e032 0.783, e036 0.789, e040 0.793. r6_ca, r5_cmid and r7_ctd finished.

Best after round 7: **r5_dekr_w32_t9_cmid_e040_pool3**, val P 0.887 / R 0.717 / F1 0.7929 / gmF1 0.7164
(target 0.801 / 0.751); config `configs/r7_cmid_e040_pool3.json`.

Next ideas (last round): collect r6_off; if its e040 beats 0.7929, freeze it (same predictor, its own shuffle), else
freeze cmid e040. Run the harness `--bench` timing for the frozen config. Everything else tried in rounds 5-7 moved
F1 by < 0.005 (augmentation, ensembles, offset weight, W48, CTD refinement, all prediction-time changes), so the DLC
baseline is at a plateau around 0.79.

## Round 8: freeze (2026-11-19 ~08:55-09:10 UTC)

- Stopped `r6_off` (shuffle 22, cmid + wide dilated offset head) at epoch 23/40: **not finished**; last evaluated
  snapshot e020 (0.747, cmid e020 0.738; lead at e004-e020 noise-sized). Recorded as
  `r6_dekr_w32_t9_cmid_off30d2_stopped_e023` in results.jsonl. No jobs of mine remain on pose-c.
- Frozen: **r5_dekr_w32_t9_cmid_e040_pool3** (best.json) in `final/` (local and `/workspace/pb/methods/dlc/final/`):
  self-contained `predictor.py` (DEKR path only), `config.json`, `weights/` (snapshot-040.pt 119 MB, sha256 d0a06d41...,
  pytorch_config.yaml), `setup_env.sh` + `requirements.lock.txt`, README.md.
- Verify: harness run_predictor.py (--batch 8) + score.py on pose-c: P 0.8871 / R 0.7167 / F1 0.7929 / gmF1 0.7164,
  byte-identical to best_val_preds.json. A venv built from scratch by setup_env.sh (HF hub offline, empty cache)
  gives byte-identical predictions; it was deleted afterwards. Batch size changes only float noise (--batch 32 F1 0.7931,
  --batch 1 0.7930).
- Preliminary timing (`final/prelim_timing.json`, A40, GPU otherwise idle, CPU quota 7.65 cores): bs1 10.4 crops/s
  (p50 99 ms), bs8 38.3, bs32 41.8 crops/s.
- Total GPU time over the campaign: ~58 h wall-clock run time on the shared A40 (sum of training-log durations 55 h
  + evaluation); results.jsonl `train_gpu_hours` is cumulative per snapshot and should not be summed.

## Final readout (2026-11-19 ~13:05 UTC)

- Frozen version is single-pass, so `final/config_single.json` = `final/config.json`; val re-run: F1 0.7929 / gmF1 0.7164
  (byte-identical to val_preds.json).
- `final/test_preds.json` and `final/test_preds_single.json`: 553 test_public uids each, identical, unscored.

## Base readout (2026-11-19 ~13:30 UTC)

- Paper reports base performance only (one model, one pass per crop). Frozen cmid e040 is already base and the best
  single model on val, so `final/config_base.json` = `final/config.json`. Val: P 0.8871 / R 0.7167 / F1 0.7929 /
  gmF1 0.7164 (fp32); `final/val_preds_base.json`, `final/test_preds_base.json` (553 uids, unscored), both
  byte-identical to the frozen outputs. No leftover processes from the stopped attempt were found on pose-c.
