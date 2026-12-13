# keypoint_rcnn ledger

Method: torchvision 0.22.1 `keypointrcnn_resnet50_fpn` (COCO_V1 weights), torch 2.7.1+cu128, venv on pose-a at
`/workspace/pb/methods/keypoint_rcnn/venv`. Code: `code/` (common.py, train.py, sweep.py, predictor.py).

Encoding: every annotated arm = one instance (class "arm"), box = bbox of the arm centreline padded 8 px,
K keypoints evenly spaced by arc length on the Chaikin-smoothed `arms_raw` (base -> tip), all visible
(keypoints pushed out of frame by augmentation get visibility 0). New RPN head for 5 aspect ratios
(0.25..4) x anchor sizes 16..256; new keypoint predictor for K. Augmentation: h/v flips (identity
keypoint permutation), rotation +-180 deg (p 0.7) with scale jitter exp(+-0.15), brightness/contrast/colour gain.
SGD momentum 0.9, lr 0.01, wd 1e-4, 500-iter warmup + cosine, bs 8, AMP. Neighbouring stars left as negatives
(no ignore masking) unless noted.

Post-processing (chosen on val by sweep.py over saved raw detections): score threshold, extra box NMS,
polyline NMS (symmetric mean NN distance below d px -> drop the lower-scored arm), optional Chaikin smoothing.
Polyline = the K predicted keypoints, base -> tip.

## Round 1 (2026-11-17/18)

- smoke (160 crops, 1 epoch): pipeline check only; train -> raw dets -> postprocess -> score.py runs. F1 0 (untrained). Not a result.
- e01_K12_s512 (24 ep): ABORTED at epoch 3. GPU process grew to 11.6 GB reserved (> 11 GB share) and
  pose-a became shared with yolo_pose (0.38 -> ~0.8 s/it), so 24 epochs would not finish this round.
  Fix: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + `set_per_process_memory_fraction` (--mem_frac).
- e02_K12_s512_ep16: same recipe, 16 epochs, cap 0.42. ~5.4 GB.
- e03_K12_s800_bs4_ep12: input upscaled to 800 (min_size=max_size=800), bs 4, lr 0.005, 12 epochs, cap 0.22 (~4.3 GB).
  Runs concurrently with e02 (my total < 11 GB).
  -> e03 STOPPED at iter ~900 (epoch 1): GPU at 100 % with yolo_pose's jobs, e02 dropped to ~1.5 s/it; neither run
  would finish this round. Kept e02 (shorter); the 800-px idea is re-queued.
- Pod finding: pose-a has a ~7.65-core CPU quota (cgroup cpu.max 765000/100000), shared with yolo_pose; heavy CPU
  work (my first 16-process sweep) throttles training. sweep.py rewritten to cache chamfers once (exact scorer
  matching) and run with 2-3 processes.
- e02 epoch 4 (lr still high), in-training eval: thr 0.7 F1 0.644. Sweep on epoch-4 dets: best thr 0.8, box NMS 0.7,
  poly NMS 9 px -> P 0.753 R 0.621 F1 0.681 gF1 0.617 (sweep number, not score.py). Precision is the weak side.
- e02 epoch 8 sweep: thr 0.8, box NMS 0.7, poly NMS 11 -> F1 0.705 (P 0.804 R 0.627). Chaikin smoothing of the
  output (smooth=2): +0.002 only. Error breakdown at thr 0.8 / NMS 0.7 / poly 9 (diag in sweep.py --diag):
  FP 867 = 575 near misses (best chamfer 8-16 px), 270 far (>16, neighbours/spurious), 22 duplicates;
  FN 1728 = 792 near misses, 821 missed outright, 115 lost to one-to-one. => localisation, not detection, is
  the main loss. diag_loc.py: near misses are off along the whole arm (median 10 px) and worst at the base
  (median 20 px, the crowded central disk); even matched arms have base error median 8.5 px vs tip 3.8 px.
- Flip TTA (code: common.raw_detections_tta / fuse_views): run original + h, v, hv flips, map back, greedy-cluster
  detections across views (sym. mean NN < 10 px, one per view), score-weighted mean keypoints, score = sum/4.
  On the epoch-11 snapshot of e02: no TTA F1 0.740 (thr 0.8, poly 11) vs TTA4 F1 0.762 (P 0.851 R 0.690,
  thr 0.8, poly 9): +0.022. First implementation of the fusion was slow (1.4 s/crop CPU); vectorised
  (pairwise distances on 24-point resampled keypoint polylines) before the final e02 readout.
- **e02_K12_s512_ep16 final (score.py)**: thr 0.8, box NMS 0.7, poly NMS 11, no TTA -> P 0.832 R 0.679
  **F1 0.748**, gF1 0.686, F1 3-7 / 8-12 / 13+ = 0.630 / 0.720 / 0.838, median chamfer 2.84 px. 2.3 GPU-h (shared GPU).
  In-training eval (thr 0.7, no poly NMS) epochs 4/8/12/16: 0.644/0.680/0.714/0.725, still rising at the end ->
  longer schedule should help. Current best. Note: pod system python3 lacks scipy, so score.py is run with
  the method venv python (same script, same numbers).
- Gotcha: inference on the shared GPU is slow (4-view TTA dump of 478 crops took > 20 min); `pkill -f` patterns
  that appear in the ssh command line kill the command itself (lost one TTA dump that way).

### Left running at end of round 1 (collect in round 2)
- tmux `e03q` -> **e03_K12_s800_bs4_ep16** (800 px, bs 4, lr 0.005, 16 ep, box_batch 256 for speed, 5 workers),
  started 01:30, ~0.5 s/it, 16,240 iters -> ends ~04:00 PST. In-training evals every 4 epochs in its log.txt;
  val_raw_e016.pt for the sweep.
- tmux `tta_fin` -> TTA4 raw dets for e02 final checkpoint (runs/e02_K12_s512_ep16/raw_tta4_e016.pt) then
  sweep -> sweep_raw_tta4_e016.txt. Next: make_preds.py with the best setting + score.py; expected ~+0.02 F1.

### Next ideas
1. Collect e03 (800 px) and e02 TTA4; apply TTA to whichever is better.
2. Longer schedule (24-36 ep) at the better resolution; K 16/20; pad; kp_res 112 (finer heatmaps).
3. Base keypoints are the worst (crowded centre): try boxes padded more toward the base, or drop/extrapolate
   the base keypoint; keypoint-score-based truncation; outlier keypoint rejection.
4. Speed: inference is slow; profile (torchvision heatmaps_to_keypoints is a per-ROI loop).

## Round 2 (2026-11-18, 02:10-05:40 PST)

- Looked at val predictions vs arms_gt (code/viz.py): in crowded/crossing stars single keypoints jump to a
  neighbouring arm (zig-zag polylines); dim/blurry crops lose short arms.
- **Keypoint decoding replaced** (common.install_kp_decoder; post-processing of the standard model's heatmaps):
  top-M=6 local maxima per keypoint heatmap (quadratic sub-bin refinement), then Viterbi over the K keypoints
  minimising -log softmax + beta * ||2nd difference||^2 / h^2. Brute-force checked. Vectorised over ROIs, it is
  also ~10x faster than torchvision's per-ROI bicubic loop (val dump 13.7 crops/s on the shared GPU vs > 20 min
  for a 4-view dump). Offline sweeps: code/dump_cands.py (raw dets + candidates, all flip views) ->
  code/redecode.py (beta, TTA fusion, rescoring) -> code/sweep.py.
  e02 no TTA, beta 0 / 1 / 3 / 10: F1 0.748 / 0.759 / 0.760 / 0.760 (beta 0 reproduces torchvision's 0.748).
  **e02_v3** score.py: P 0.813 R 0.713 F1 0.760 gF1 0.694.
- Killed the round-1 `tta_fin` dump (slow torchvision decode, obsolete). TTA fusion made ~10x faster
  (torch.cdist for pairwise polyline distances, vectorised greedy clustering; checked identical output).
- **e02_tta4_v3** (4 flip views, fuse 10 px, beta 3, thr 0.7, no box NMS, poly NMS 9), end to end through
  harness/run_predictor.py + configs/e02_tta4_v3.json and score.py: P 0.828 R 0.733 **F1 0.778** gF1 0.712,
  F1 3-7/8-12/13+ = 0.656/0.748/0.878, chamfer 2.79 px. New best. (TTA beta 1: 0.774.)
- Path-likelihood rescoring (score x exp(gamma (mean kp log-prob + 4.5))): mean log-prob predicts whether a
  detection is within 8 px of an arm far better than the box score (AUC 0.77 vs 0.66, code/rescore_diag.py), but
  on F1: gamma 0.4 -> 0.7788 (+0.0007, gF1 -0.010), gamma 0.8 -> 0.771. Not adopted (kp_gamma 0).
- Error breakdown at the best setting: FP 728 = 478 near misses + 208 far + 42 dups; FN 1280 = 662 near +
  492 missed + 126 taken. Recall by GT length: < 40 px 34 %, 40-80 px 61 %, >= 80 px 81 % -> short arms are
  mostly missed. Near misses are now offset along the whole arm (median 9-10 px at every keypoint), not just
  at the base -> testing whether TTA fusion (10 px) averages adjacent arms (fuse_dist sweep).
- e03 (800 px) epoch-8 sweep: F1 0.701 (thr 0.9, grid edge) vs e02 epoch 8 0.704: no early sign that 800 px helps.
- Launched **e04_K12_s512_bs4_ep32** (tmux `e04`, 02:38): e02 recipe at bs 4 / lr 0.005 / box_batch 256,
  32 epochs (e02 was still improving at 16), 2.7 GB. ~0.57 s/it x 32,480 it -> ends ~07:45 PST (next round).
- TTA fusion distance (e02, beta 3, 4 views): 6 / 8 / 10 / 14 px -> 0.7791 / 0.7776 / 0.7781 / 0.768 (sweep):
  flat for 6-10, so fusion is not averaging neighbouring arms. Kept 10.
- Multi-scale TTA (dump_cands.py test sizes 512,640 x 4 flips = 8 views, fuse 8): 0.7782 = no gain for 2x cost. Not adopted.
- Per-family F1 at the best setting (sweep.py --diag now prints it): starseg 0.742, starseg_lab 0.752,
  arm_pit 0.891, sleepy_stars 0.841. Looking at val crops: the grey low-contrast lab/side views produce
  whole-arm parallel offsets and missed arms; clear top-down crops are near perfect.
- **e03_K12_s800_bs4_ep16** collected: in-training evals below e02 at every epoch; final, TTA4 + beta 3 (thr 0.8,
  poly 9), score.py: P 0.836 R 0.706 F1 0.765 gF1 0.689. Single view + beta 3: 0.753 (e02 0.760).
  -> 800 px input does not help this model; stay at 512. 2.67 GPU-h.
- BUG (fixed): train.py's in-training eval ran `python3 harness/score.py` and the pod's system python3 now lacks
  scipy -> **e04 crashed at its epoch-8 eval** (03:57, after 8,120 iterations; last.pt of epoch 8 was saved).
  Eval now uses sys.executable (venv). Added --resume + --start_epoch (continues the cosine schedule; SGD momentum
  is not restored): e04 resumed from its epoch-8 checkpoint at 04:15 (tmux `e04r`, copy in runs/e04.../ep8.pt).
- BUG (fixed): dump_cands.py failed its alignment assert on e03 because an image with zero ROIs skipped the
  candidate stash; empty entries are stashed now (e02 results unaffected: no empty images there).
- Launched **e05_K12_s512_bs4_ep32_photo2** (tmux `e05`, 04:15): e04 recipe + stronger photometric augmentation
  (common.ArmDataset photo=2: contrast towards mean p0.3 x0.4-1, gamma 0.6-1.6 p0.3, grey p0.2, Gaussian blur
  sigma 0.5-2 p0.25, noise sd 2-8 p0.25), aimed at the weak low-contrast families. Paired with e04 (same
  schedule) as a clean ablation. Checked augmented samples visually (labels aligned).
- Post-processing is saturated around F1 0.778 on e02 (all sweep numbers, TTA4): beta 10 0.7784, M=10 peaks
  (single view) 0.7600 vs 0.7596, Chaikin smooth 2 on the output 0.7779, multi-scale 0.7782, rescoring 0.7788.
  None adopted; further gains have to come from the trained model.
- Round-2 best: **e02_tta4_v3, F1 0.7777** (P 0.828 R 0.733 gF1 0.712), was 0.7479. best.json + configs/e02_tta4_v3.json.

### Left running at end of round 2 (collect in round 3)
- tmux `e04r` -> **e04_K12_s512_bs4_ep32** (resumed at epoch 8; ~0.55-0.6 s/it; ends ~08:00 PST). In-training
  evals (beta-0 decode, poly NMS 6, thr 0.3/0.5/0.7) at epochs 16/24/32 in its log.txt.
- tmux `e05` -> **e05_K12_s512_bs4_ep32_photo2** (started 04:15; ends ~09:30 PST).
- tmux `post_e04` / `post_e05` wait for "done" in each log, then run code/post_eval.sh (4-view candidate dump,
  Viterbi beta 3, single-view + TTA4 sweeps, make_preds + score.py of the best TTA setting) ->
  runs/<exp>/post_eval.log, sweep_v3.txt, sweep_t4v3.txt, final/metrics_t4v3.json. Log both in results.jsonl.
  If a run crashed, the waiter loops forever: kill the tmux session.

### Next ideas (round 3)
1. Collect e04 (length) and e05 (photometric aug) vs e02 (0.760 single view / 0.778 TTA4). If e05 > e04, keep photo2.
2. If longer training helps, a fine-tune continuation or 48-epoch run from the best recipe.
3. Short arms (< 40 px) are recalled at 34 %: try smaller anchors (8 px) / lower RPN NMS for small boxes, or
   oversample crops with short arms. kp_res 112 is low priority (near misses are whole-arm offsets, not quantisation).
4. Speed: the predictor with TTA4 runs ~1.9 crops/s on the saturated shared GPU (batch 4); single view 13.7 crops/s.

## Round 3 (2026-11-18, 04:47- PST)

- Collected status at start: e04 (resumed) at epoch 12 of 32, e05 at epoch 4 of 32; both ~0.54 s/it, so e04 ends
  ~07:45 and e05 ~09:00 PST (post_e04 / post_e05 waiters still armed).
- Near-miss anatomy of e02_tta4_v3 (local script, scorer-style greedy matching): 478 unmatched predictions with
  best chamfer 8-16 px: 356 lateral (both directed NN means ~10 px: a parallel offset along the whole arm),
  96 too short (pred->GT 5 px, GT->pred 15 px), 26 too long. 411 of the 478 are in starseg / starseg_lab.
  Viewed the worst crops: blurry grey side views where the arm centreline is genuinely ambiguous; no
  systematic geometric bias to correct in post-processing.
- Keypoint RoI truncation check (e02 raw_v3, score >= 0.8): 11 % of decoded base/tip keypoints lie < 3 px from
  the RoI edge (GT is padded 8 px), i.e. the box head's box cuts the arm and the heatmap cannot reach the end.
  -> **r3_expand** (code: common.expand_boxes / set_kp_box_expand, KP_EXPAND env in dump_cands.py): enlarge the
  keypoint RoIs at test time only, each side + 0.05 x max(w, h): single view beta 3 sweep F1 0.7481
  (P 0.800 R 0.703) vs 0.7596 without. Worse; stopped the larger settings. The keypoint head uses the box
  extent as a prior (ends near the box corners), so test-time enlargement mislocates the ends.
- Launched **e06_K12_s512_bs4_ep24_kpx10** (tmux `e06`, 05:05): e04 recipe (bs 4, lr 0.005, box_batch 256) for
  24 epochs with keypoint RoIs enlarged by 0.1 x max(w, h) per side in training AND test (train.py --kp_expand
  0,0.1: the RoIAlign input and the heatmap targets of positive proposals; dump_cands.py / predictor.py default
  to the run's training expansion). Hypothesis: with enlarged RoIs the head must find arm ends from the image,
  not from the box corners, and ends outside a tight proposal remain supervised (torchvision drops keypoints
  outside the RoI from the loss). Smoke-tested on pod CPU (expansion applied to pool and loss). ~0.55 s/it,
  24,360 its -> ends ~09:00 PST.
- **Ensemble e02 + e03** (code/ens.py: decode every flip view of both models' dump_cands files with Viterbi beta 3,
  fuse all 8 views, score = sum/8): thr 0.7, poly NMS 9 -> score.py P 0.837 R 0.734 **F1 0.7825** gF1 0.715
  (offline path) vs 0.7777 single model. +0.005 for 2x inference cost.
- Length-dependent threshold (sweep.py --len_grid: arms predicted shorter than L use thr_s) on e02 TTA4: best
  0.7790 vs 0.7781: nothing. Missed short GT arms (< 40 px: 229 of 352 missed, 222 in starseg / starseg_lab) are
  foreshortened stubs at the disk in side views (viewed 6 crops); the nearest prediction is 13-29 px away, so a
  lower threshold has nothing to recover.
- Far false positives (208 at the best setting; local analysis): 25 have the tip closer to the star centre than
  the base (no TP does: 2 of 3,521), and 39 have a base > 80 px from the median predicted base (9 TPs do).
  -> **central-star filter** (common.center_filter, used by postprocess / predictor / make_preds.py): centre =
  median predicted base (>= 3 arms); drop arms pointing inwards (`outward`) or with base > base_rel x median arm
  length from the centre. score.py on e02_tta4_v3 preds: outward only 0.7797, + base 60 px 0.7788, + base_rel
  0.5 / 0.7 / 1.0: 0.7796 / 0.7798 / 0.7794 -> outward + base_rel 0.7.
  **e02_tta4_v3_ow** end to end (run_predictor.py + configs/e02_tta4_v3_ow.json + score.py): P 0.836 R 0.731
  **F1 0.7801** gF1 0.715, F1 3-7/8-12/13+ = 0.657/0.751/0.881, chamfer 2.79 px. New best (+0.0024).
  Ensemble + filter (offline): P 0.848 R 0.732 **F1 0.7857** gF1 0.718 (thr 0.65 also 0.7857).
  post_eval.sh now also writes final/metrics_t4v3_ow.json (filter applied to the best TTA setting).
- predictor.py now accepts a list of checkpoints (ensemble: all flip views of all models fused; each model keeps
  its own input size). configs/ens_e02e03_tta4_v3_ow.json. Its end-to-end check was started and **stopped**:
  with three trainings running it put my GPU use at 12.1 GB (> 11 GB share); e04/e05 have grown to 3.7-3.8 GB
  each under their 0.17 caps. Re-run it when a training finishes.
- Same reason: e06 restarted at 05:50 from its epoch-3 checkpoint (runs/.../ep3.pt, --resume --start_epoch 3,
  momentum not restored) with --mem_frac 0.11 (tmux `e06r`); my total is now 10.3 GB.
- Shared-GPU slowdown: with three of my trainings + yolo_pose, each run is at ~0.78-0.8 s/it (was 0.54).
- BUG (fixed): e06 (now capped at 0.11) went out of memory in its epoch-8 in-training eval (val batch 16 at
  07:00); last.pt of epoch 8 was saved. train.py has --eval_bs; e06 resumed from epoch 8 (runs/.../ep8.pt) with
  --eval_bs 4 (tmux `e06r2`, 07:04). Its epoch-8 eval is lost.
- In-training evals (argmax decode, poly NMS 6, thr 0.7; not comparable to the final post-processed numbers):
  e02 (16 ep) ep8 0.680 / ep16 0.725. e04 (32 ep) ep16 0.677 / **ep24 0.718** (R 0.783, LR still at 30 %).
  e05 (32 ep + photo2) ep8 0.641 / **ep16 0.692** vs e04 ep16 0.677: photometric augmentation is +0.015 at the
  same point of the same schedule.
- Round-3 best: **e02_tta4_v3_ow F1 0.7801** (single model, end to end). Ensemble e02+e03 + filter 0.7857 (offline).

### Left running at end of round 3 (collect in round 4)
- tmux `e04r` -> e04_K12_s512_bs4_ep32: epoch 25 at 07:07, ~0.75 s/it -> ends ~08:50 PST; `post_e04` then runs
  post_eval.sh (~30 min on the shared GPU) -> runs/e04.../post_eval.log, final/metrics_t4v3.json and
  final/metrics_t4v3_ow.json (with the central-star filter).
- tmux `e05` -> e05_K12_s512_bs4_ep32_photo2: epoch 16 at 07:07 -> ends ~10:00-10:30; `post_e05` the same.
- tmux `e06r2` -> e06_K12_s512_bs4_ep24_kpx10 (kp RoI expansion 0.1 in train + test): epoch 9 at 07:07 -> ends
  ~10:15; `post_e06` the same (dump_cands.py applies the run's kp_expand from its cfg).
- My GPU use: e04 3.8 + e05 3.8 + e06 2.7 GB = 10.4 GB. Do not start another GPU job until e04 has finished.
- If a run crashes, its post_* waiter loops forever: kill that tmux session.

### Next ideas (round 4)
1. Collect e04 / e05 / e06 (score the _ow output with score.py; log t4v3 and t4v3_ow). Expected from the
   in-training evals: e04 > e02, e05 > e04.
2. If photo2 and/or kp_expand help: combine them in one run (photo2 + kp_expand if e06 > e04-at-24 epochs),
   32-40 epochs; start it as soon as e04 frees its GPU share.
3. Ensemble the best two or three single models (predictor.py takes a list; configs/ens_*.json); verify end to
   end with run_predictor.py when GPU share allows. Report both the best single model and the ensemble
   (2-3x inference cost) so the paper can choose.
4. Not worth more time: test-time RoI enlargement, length-dependent thresholds, multi-scale TTA, 800 px input.

## Round 4 (2026-11-18, 07:08- PST)

- Status at start: e04 epoch 25/32 (0.64 s/it, ends ~08:35), e05 epoch 17/32 (ends ~10:00), e06 epoch 9/24
  (0.49 s/it, ends ~09:15). My GPU use 10.4 GB; yolo_pose has ~6.6 GB; GPU at 100 %.
- Hypothesis for the next run: the keypoint head pools every arm RoI to 14 x 14 (torchvision default); a
  diagonal arm with a 110 x 110 px box gets ~8 px per cell, coarse next to the ~10 px parallel offsets that
  make most near misses. --kp_roi 28 (heatmap 112) gives the head 4x finer input. CPU smoke test on the pod:
  forward/backward/eval run, keypoint loss at init 9.45 = log(112^2) as expected.
- Armed tmux `e07` (code/launch_e07.sh): waits until e04's post_eval has finished its GPU dump (raw_v3.pt),
  then trains **e07_K12_s512_bs4_ep24_photo2_roi28** (e04/e05 recipe + photo2 + kp_roi 28, 24 epochs, cap 0.18)
  and runs post_eval.sh on it when done. 24 epochs so that it finishes within round 5.
- (round 4 ended without a write-up; its runs are collected in round 5 below.)

## Round 5 (2026-11-18, 13:06- PST; the orchestrator calls this "round 2" after a restart)

- Status at start: e04, e05, e06 finished and post_eval'd (round 4's waiters); e07 at epoch 17/24 (~1.0 s/it).
- **e04_K12_s512_bs4_ep32** (32 ep): TTA4 + Viterbi, thr 0.8, poly 9 -> score.py P 0.849 R 0.734 F1 0.787;
  + central-star filter 0.7897. Single view 0.773 (e02 0.760). Length: +0.009 over e02.
- **e05_K12_s512_bs4_ep32_photo2**: TTA4 0.7898; **+ filter (e05_t4v3_ow) P 0.853 R 0.738 F1 0.7917 gF1 0.726**,
  F1 3-7/8-12/13+ = 0.685/0.754/0.894, chamfer 2.71 px. Single view 0.7794. photo2: +0.002 to +0.006 over e04.
- **BUG found and fixed (common.set_kp_box_expand)**: the keypoint-RoI expansion wrapper was created after
  `model.eval()` and stayed in training mode, so in dump_cands.py / predictor.py the RoIAlign used the tight box
  while the heatmap was mapped onto the enlarged box (keypoints pushed outwards by ~1/0.83). Found because e06's
  post_eval (0.7557, chamfer 3.69) was far below its in-training eval (score.py on its val_raw_e024.pt:
  0.709 at thr 0.7 / poly 6 vs 0.646 for the dump decoded the same way); code/diag_expand.py now gives identical
  keypoints on both paths. This also invalidates the round-3 "r3_expand" test-time-enlargement result.
  Also made the expansion per model (the wrapper sets it before each pool) so predictor.py can ensemble models
  with and without expansion.
- **e06_K12_s512_bs4_ep24_kpx10** re-evaluated with the fix: TTA4 P 0.840 R 0.741 F1 0.7872, + filter 0.7887;
  single view 0.7747. Equal to e04 (32 ep) in 24 epochs -> expansion helps a little; combined with photo2 in e08.
- **e07 (photo2 + kp_roi 28) stopped** at epoch 17: in-training evals ep8 0.614 / ep16 0.687, below e05/e06 at
  the same epochs with a worse chamfer. Finer keypoint RoIs do not help.
- Ensemble e04 + e05 (8 views, code/ens_eval.sh): 0.7926 with the filter, +0.001 over e05 for 2x cost. Not adopted.
- Launched **e08_K12_s512_bs4_ep32_photo2_kpx10** (tmux `e08`, 13:22 PST; code/launch_e08.sh): e05 recipe +
  kp_expand 0,0.1, 32 epochs, then post_eval.sh. ~0.30-0.35 s/it (yolo_pose's big job finished).
- Added `--backbone resnet101` (common.build_model): ImageNet ResNet-101 body (torchvision weights, frozen BN,
  conv1/layer1 frozen as in the R50 model) with the COCO keypoint model's FPN, RPN and heads (C2-C5 channels match).
  Launched **e09_K12_s512_bs4_ep32_photo2_kpx10_r101** (tmux `e09`, 13:33 PST; code/launch_e09.sh): e08 recipe
  with the R101 body. Hypothesis: the remaining errors are ambiguous low-contrast arms (lateral near misses), a
  feature problem rather than a decoding one. ~0.40 s/it, 3.1 GB.
- **e05_tta4_v3_ow end to end** (run_predictor.py + configs/e05_tta4_v3_ow.json + score.py): P 0.854 R 0.739
  **F1 0.7921** gF1 0.725, F1 3-7/8-12/13+ = 0.686/0.755/0.894, chamfer 2.71 px; 478 crops in 186 s on the shared
  GPU. **New best** (was 0.7801). best.json updated.
- Ensemble e05 + e06 (different recipes): offline 0.7946, end to end (configs/ens_e05e06_tta4_v3_ow.json, per-model
  expansion) **0.7940**, 438 s. +0.002 for 2.4x inference time; reported, not adopted.
- In-training evals at epoch 8 (thr 0.7, argmax decode; same 32-epoch schedule): e05 (R50, photo2) 0.641,
  e08 (R50, photo2 + kpx) 0.652, **e09 (R101, photo2 + kpx) 0.705** (P 0.719 R 0.691, chamfer 3.10).
  The deeper backbone is the first change since TTA/Viterbi with a large effect.
- Stopped **e08** at epoch 9 (14:50 PST; 1.3 GPU-h) to give its GPU share to a bigger backbone; its epoch-8 eval
  stays as the R50 control. Launched **e10_K12_s512_bs4_ep32_photo2_kpx10_x101** (tmux `e10`; code/launch_e10.sh):
  e09 recipe with an ImageNet ResNeXt-101 32x8d body (torchvision weights), cap 0.24.
- e09 (R101) in-training eval at epoch 16 (thr 0.7): **F1 0.729** (P 0.701 R 0.760, chamfer 2.92) vs e05 0.692 and
  e04 0.677 at epoch 16 of the same schedule; it already equals e05's epoch-32 value (0.728). Expect a clear gain
  after post-processing (e05: in-training 0.728 -> 0.792 with TTA + Viterbi + filter).
- Round-5 best: **e05_tta4_v3_ow F1 0.7921** (end to end). Ensemble e05+e06 0.7940 (end to end, 2.4x cost).

### Left running at end of round 5 (collect in round 6 / orchestrator round 3)
- tmux `e09` -> **e09_K12_s512_bs4_ep32_photo2_kpx10_r101**: epoch 16 at 16:15 PST, ~0.63 s/it -> training ends
  ~19:05 PST, then post_eval.sh (4-view dump, sweeps, final/metrics_t4v3.json and final/metrics_t4v3_ow.json)
  ~19:45. Score: read final/metrics_t4v3_ow.json; then verify end to end (configs: copy e05_tta4_v3_ow.json with
  e09's last.pt and the thr chosen by post_eval; predictor applies the run's kp_expand automatically).
- tmux `e10` -> **e10_K12_s512_bs4_ep32_photo2_kpx10_x101** (ResNeXt-101 32x8d): epoch 8 at 16:15, ~0.65 s/it ->
  ends ~21:00 PST + post_eval. 5.5 GB (cap 0.24); my total with e09 is 9.1 GB, so do not start a GPU job until
  one of them finishes (a predictor check needs ~1.7-2.4 GB).
- If a training crashes, the launch script skips post_eval (it checks for "done" in log.txt).

### Next ideas (next round)
1. Collect e09 / e10; if the deep backbones win as the epoch-8/16 evals suggest, the next run is the better of
   the two for longer (40-48 epochs) or at bs 8, and/or resnext101_64x4d / wide_resnet101_2.
2. Ensemble of the two deep-backbone models (different bodies decorrelate more than e04+e05 did).
3. Re-sweep post-processing on the new model (thr 0.75-0.85, poly NMS 7-11, base_rel) since it is model-specific.
4. Not worth more time: kp_roi 28, 800 px input, test-time-only RoI enlargement, same-recipe ensembles.

## Round 6 (2026-11-18, 16:16- PST; orchestrator "round 3")

- Status at start: e09 (R101) epoch 17/32 (~0.6 s/it, training ends ~19:00 PST), e10 (X101 32x8d) epoch 8/32
  (~0.68 s/it, ends ~21:00). My GPU use 9.1 GB (+ yolo_pose 6.6 GB, GPU at 99 %).
- e10 in-training eval epoch 8 (thr 0.7): **F1 0.714** (P 0.670 R 0.764, chamfer 3.05) vs e09 (R101) 0.705 and
  e05 (R50) 0.641 -> keep both running; capacity of the body still pays.
- **e09_snap16** (copy of e09's epoch-16 last.pt, LR still at 50 %; post_eval.sh with MF=0.07 so my total stays
  < 11 GB; post_eval.sh now takes MF from the environment, default 0.12): single view + Viterbi beta 3 F1 0.7692
  (thr 0.8, poly 9); TTA4 score.py **P 0.879 R 0.705 F1 0.7825** gF1 0.719; + central-star filter 0.7817 (the filter
  does not help here). Mid-schedule snapshot already above e02/e04-at-16-epochs and 0.007 below the finished e05
  (0.7898 TTA4); TTA gain is smaller (+0.013) than for e05. The final e09 should land above e05.
- Offline ensemble e05 + e09_snap16 (code/ens_eval.sh, 8 views): thr 0.7, poly 11, + filter -> score.py
  P 0.869 R 0.726 F1 0.7914: no gain over e05 alone (0.7921). Not adopted; revisit with the finished e09/e10.
- Armed tmux `e11` (code/launch_e11.sh): waits for e09's post_eval to finish, runs code/e2e_check.sh on e09
  (writes configs/e09_tta4_v3_ow.json from post_eval's best 4-view setting; run_predictor.py + score.py ->
  runs/r6_e2e/metrics_e09_tta4_v3_ow.json; note the filter is on in that config), then trains
  **e11_K12_s512_bs4_ep32_photo2_kpx10_x101_64x4d** (e10 recipe with an ImageNet ResNeXt-101 64x4d body, the
  strongest ResNet-family ImageNet weights in torchvision; cap 0.22, eval_bs 2) + post_eval. CPU smoke test OK
  (116.8 M params). Hypothesis: body capacity is still the lever (R50 0.641 < R101 0.705 < X101-32x8d 0.714 at ep8).
- e10 (X101 32x8d) in-training eval epoch 16 (thr 0.7): F1 0.733 (P 0.686 R 0.787) vs e09 0.729 at epoch 16.
- **e09_K12_s512_bs4_ep32_photo2_kpx10_r101 finished** (5.53 GPU-h shared): in-training evals ep8/16/24/32
  0.705/0.729/0.739/**0.749** (e05 ep32 0.728). post_eval (score.py, offline): single view + Viterbi 0.7889
  (thr 0.85; e05 0.7794), TTA4 P 0.855 R 0.752 **F1 0.8002**, + filter P 0.860 R 0.752 **F1 0.8020** gF1 0.739.
  Deep body: +0.010 single view, +0.010 TTA4 + filter over e05 at the same schedule.
- **e09_tta4_v3_ow end to end** (code/e2e_check.sh: configs/e09_tta4_v3_ow.json = e05 config with e09's last.pt,
  thr 0.8, poly 9, filter on; run_predictor.py + score.py): P 0.859 R 0.751 **F1 0.8015** gF1 0.739,
  F1 3-7/8-12/13+ = 0.692/0.770/0.898, chamfer 2.71 px; ~3.5 min for 478 crops on the shared GPU.
  **New best** (was 0.7921), and it matches our pipeline's pooled F1 (0.801); group-macro F1 is still below ours
  (0.739 vs 0.751). By arm count it is equal on 3-7 (0.692 vs 0.692), above on 8-12 (0.770 vs 0.762) and below on
  13+ (0.898 vs 0.908), so the group-macro gap comes from the spread over animals, not one arm-count bin.
  best.json updated.
- e11 (ResNeXt-101 64x4d) started 19:28 PST from the `e11` waiter, 5.0 GB; my GPU total 10.5 GB (e10 5.5 + e11 5.0).
- Round-6 best: **e09_tta4_v3_ow F1 0.8015** (end to end).

### Left running at end of round 6 (collect next round)
- tmux `e10` -> **e10_K12_s512_bs4_ep32_photo2_kpx10_x101** (X101 32x8d): epoch 25 at 19:28 PST, ~0.68 s/it ->
  training ends ~20:55 PST, then post_eval.sh (~25 min) -> runs/e10.../final/metrics_t4v3{,_ow}.json.
  Then end-to-end check: `bash code/e2e_check.sh runs/e10_K12_s512_bs4_ep32_photo2_kpx10_x101 e10_tta4_v3_ow`
  (needs ~1.7 GB GPU; fine once e10's training has freed its 5.5 GB).
- tmux `e11` -> **e11_K12_s512_bs4_ep32_photo2_kpx10_x101_64x4d**: started 19:28 PST, 32,480 its at 0.68 s/it (4.9 GB)
  -> training ends ~01:40 PST, post_eval ~02:10. In-training evals at epochs 8/16/24/32 in its log.txt.
- If a training crashes, its launcher skips post_eval (checks "done" in log.txt).

### Next ideas (next round)
1. Collect e10; ensemble e09 + e10 (different deep bodies; offline code/ens_eval.sh with both cands4.pt, then
   end to end with predictor.py's checkpoint list). Same-recipe R50 ensembles gave only +0.001-0.002, but these
   bodies differ more.
2. If e10 > e09: a longer (40-48 epoch) run of the better deep body once e11 shows its epoch-8/16 trend; R50 gained
   +0.009 from 16 -> 32 epochs and e09's in-training eval was still rising at epoch 32 (0.739 -> 0.749).
3. Re-check post-processing on the deep models (filter helped e09 +0.002, hurt the snapshot -0.001; thr 0.7-0.85).
4. Not worth more time: kp_roi 28, 800 px input, test-time-only RoI enlargement, ensembles with mid-schedule snapshots.

## Round 7 (2026-11-18, 19:31- PST; orchestrator "round 4")

- Status at start: e10 (X101 32x8d) epoch 26/32 (~0.665 s/it, ends ~20:50 PST); e11 (X101 64x4d) iteration 200 of
  32,480 (started 19:28, ~0.68 s/it, ends ~01:40 + post_eval). My GPU use 10.9 GB (e10 5.5 + e11 5.4).
- e10 in-training eval epoch 24 (thr 0.7): **F1 0.761** (P 0.727 R 0.799) vs e09 (R101) 0.739 at epoch 24 -> the
  X101 32x8d body is +0.022 at the same point (it was +0.009 at epoch 8, +0.004 at epoch 16).
- Per-group breakdown of e09_tta4_v3_ow (code/group_diag.py): 180 groups; the bottom ones are single-crop starseg /
  starseg_lab groups. F1 by star size (code/size_diag.py, star extent = GT bbox): < 100 px 0.00 (2 crops, 29 arms),
  100-150 px 0.24 (4 crops), 150-200 0.79, 200-250 0.77 (272 crops), 250-300 0.82, 300-400 0.88. The worst crops
  (code/viz_uids.py) are whole-tank frames where the annotated star is small and at the frame edge; training only
  sees scale x exp(+-0.15). Added an optional zoom-out augmentation (train.py --zoom_p / --zoom_lo: scale
  zoom_lo..0.85 with a random shift; labels checked visually); not used yet (small stars are only 6 crops / 72 arms).
- Added **D4 test-time views** (common.view_image / unview_xy / VIEWS[8]: the 4 flips x transpose; dump_cands.py and
  predictor tta_views 8). CPU check: transposed views map back onto view 0 as closely as the flips (median 1.4-2.0 px).
- Re-armed tmux `e12` (code/launch_e12.sh): waits for e10's post_eval, then e2e check of e10, 8-view dumps of e10 and
  e09 (cands8.pt), then trains **e12_ft_e10_ep16_lr002** (warm-restart fine-tune of e10's epoch-32 weights, fresh
  cosine, peak lr 0.002, warmup 300, 16 epochs = 48 total) + post_eval.
- **e10_K12_s512_bs4_ep32_photo2_kpx10_x101 finished** (6.10 GPU-h shared): in-training evals ep8/16/24/32
  0.714/0.733/**0.761**/0.755 (e09 0.705/0.729/0.739/0.749; the epoch-32 value dipped below epoch 24). post_eval
  (offline, score.py): single view + Viterbi 0.7962 (thr 0.85, poly 7; e09 0.7889), TTA4 P 0.858 R 0.761 **F1 0.8062**
  gF1 0.744; + central-star filter 0.8058 (filter does not help this model, so e2e_check.sh turned it off).
- **e10_tta4_v3_ow end to end** (code/e2e_check.sh -> configs/e10_tta4_v3_ow.json: 4 flip views, Viterbi beta 3,
  fuse 10, thr 0.8, poly NMS 9, **filter OFF despite the name**; run_predictor.py + score.py): P 0.857 R 0.761
  **F1 0.8058** gF1 0.743, F1 3-7/8-12/13+ = 0.707/0.775/0.897, chamfer 2.66 px. **New best** (was e09 0.8015);
  above our pipeline on pooled F1 (0.801) and on 3-7 / 8-12 arms, below on group-macro F1 (0.743 vs 0.751), recall
  (0.761 vs 0.784) and 13+ arms (0.897 vs 0.908). best.json updated.
- **D4 TTA** (code/d4_eval.sh on cands8.pt; 8 views, fuse 10, beta 3): e10 0.8076 (P 0.870 R 0.754, gF1 0.739) vs
  4 flip views 0.8062: +0.0014 F1 but -0.0045 group-macro, 2x inference. Not adopted.
- **Ensemble e09 + e10** (4 views each, code/ens_eval.sh, offline, thr 0.8, poly 7, filter): P 0.859 R 0.763
  **F1 0.8081** gF1 0.748 (+0.002 / +0.004 over e10 for 2x inference). With D4 views (16 fused): 0.8078, no further
  gain. TTA and ensembling saturate around 0.808; reported, not adopted as the single-model best.
- **e11 (ResNeXt-101 64x4d) stopped** at epoch 16 (3.2 GPU-h): in-training evals ep8 0.688 / ep16 0.720, below e10
  (0.714 / 0.733) and e09 (0.705 / 0.729) at both points. Body capacity beyond X101 32x8d does not pay here.
- e12 (warm-restart fine-tune of e10) started 21:37 PST after the e2e check and the 8-view dumps (~0.72 s/it).
- Launched **e13_ft_e10_ep16_lr002_zoom15** (tmux `e13`, 22:40 PST; code/launch_e13.sh): identical to e12 plus
  zoom-out augmentation (--zoom_p 0.15 --zoom_lo 0.4). e12 vs e13 is a clean ablation of the zoom-out.
  My GPU use 10.8 GiB (e12 5.4 + e13 5.4).
- Round-7 best: **e10_tta4_v3_ow F1 0.8058** (single model, end to end). Ensemble e09+e10 0.8081 (offline, 2x cost).

### Left running at end of round 7 (collect next round)
- tmux `e12` -> **e12_ft_e10_ep16_lr002** (fine-tune of e10 ep32, peak lr 0.002, 16 ep): iteration 5,300/16,240 at
  22:39 PST, ~0.72 s/it -> training ends ~00:55 PST, post_eval ~01:25 (runs/e12.../final/metrics_t4v3{,_ow}.json).
  Then `bash code/e2e_check.sh runs/e12_ft_e10_ep16_lr002 e12_tta4_v3_ow` (needs ~1.7 GB GPU).
- tmux `e13` -> **e13_ft_e10_ep16_lr002_zoom15** (e12 + zoom-out p 0.15): started 22:40, ends ~01:55, post_eval ~02:25.
  Compare with e12 overall and on the small-star crops (code/size_diag.py <preds>: star extent < 150 px bins).
- If a training crashes, its launcher skips post_eval (checks "done" in log.txt).

### Next ideas (next round)
1. Collect e12 / e13; if the warm restart helps, the better one is the final single model; check the small-star
   bins with size_diag.py for e13.
2. Ensemble of the final model with e09 (different body) is worth +0.002 for 2x inference; report it next to the
   single model, the paper decides.
3. Not worth more time: ResNeXt-101 64x4d, D4 TTA, 16-view ensembles, kp_roi 28, 800 px input, test-time RoI enlargement.

## Round 8 (2026-11-18, 22:42- PST; orchestrator "round 5")

- Status at start: e12 (warm-restart fine-tune of e10) iteration 5,600/16,240 (~0.745 s/it); e13 (e12 + zoom-out)
  iteration 100 (started 22:40). My GPU use 11.1 GB (5.5 + 5.6), yolo_pose 6.7 GB, GPU at 100 % -> no room for
  another GPU job this round until e12 finishes; this round's new work is CPU-only post-processing on saved dumps
  (run locally on CPU, 8-12 threads, no local GPU).
- **Error analysis of e10_tta4_v3_ow** (scratch fn_diag / oracle scripts): 4,801 GT arms, 3,651 matched, 1,150 FN:
  419 have no prediction within 16 px, 304 are unmatched near misses (8-16 px), 427 have their nearest prediction
  matched to a neighbouring arm. Over all fused candidates (any score) 93 % of GT arms have one within 8 px; 359 FN
  have a candidate with fused score >= 0.8 within 8 px, i.e. a correct detection above threshold that the
  post-processing dropped. Of those, 332 were removed by the polyline NMS because a higher-scored near-duplicate
  (median 3.6 px away) was kept and that one sits just outside 8 px; only 21 were kept but matched to another arm.
- **Shape-aware NMS** (code/nms_sweep.py: mean distance + tip distance, distal-half distance, Hausdorff, mean or
  Hausdorff) does not beat the plain mean-distance NMS (best 0.8064 = current rule; others 0.797-0.805). The NMS
  is not removing distinct neighbouring arms; it is choosing the slightly worse of two duplicates.
- **Polyline voting** (code/vote_sweep.py, common.postprocess_vote; keypoint analogue of box voting): each kept arm
  becomes the score-weighted keypoint-wise mean of itself and every candidate with score >= floor whose nearest
  kept arm it is, within v px. e10 TTA4 (fuse 10): v 9, floor 0.6 -> 0.8108 (gF1 0.748) vs 0.8064; plateau
  0.810-0.811 for v 7-12, floor 0.2-0.6. score.py on make-preds output: P 0.861 R 0.766 F1 0.8108 gF1 0.748.
  Distances via common.pairwise_poly_dist (torch.cdist), 0.008 s/crop on CPU, identical output to the numpy path.
- **Smaller TTA fusion distance** (redecode from e10 cands4.pt, fuse 5/6/7/8/10/12/14) with/without voting
  (thr 0.8, poly 9): no vote 0.8079/0.8108/0.8095/0.8075/0.8064/0.8031/0.7968; vote 9: 0.8115/0.8119/0.8110/
  0.8117/0.8108/0.8058/0.7986. fuse 10 merged neighbouring arms across views; voting then recovers duplicates.
  Beta 2 / 5 instead of 3 (fuse 10): no change (0.8096 / 0.8103 with vote).
- Transfer check on e09 (R101): fuse 10 no vote 0.7997 -> fuse 6 + vote 0.8054 (+0.006); fuse 8 + vote 0.8024.
  D4 views (e10, fuse 10): +0.001 with vote. So fuse 6 + vote 9 is the common choice.
- e10 fuse 6 + vote 9, poly NMS 7/8/9/10 (thr 0.8): 0.8122/**0.8127**/0.8119/0.8103 -> poly 8 (plateau centre).
  thr 0.75 / 0.85 at poly 8: 0.8104 / 0.8098.
- Offline ensemble e09 + e10 (fuse 6, 8 views): poly 7 + vote 9, thr 0.8 -> P 0.866 R 0.768 F1 0.8139 gF1 0.755;
  thr 0.75 -> F1 0.8115 gF1 0.756 (first setting above our pipeline's group-macro F1 of 0.751), 2x inference.
- e12 in-training eval at its epoch 8 (= 40 total, thr 0.7): F1 0.7547 (P 0.709 R 0.806) vs e10's epoch 32 0.7553
  and epoch 24 0.7613: no gain at mid-cycle.
- Configs: configs/e10_tta4_vote.json (e10, 4 flip views, Viterbi beta 3, **fuse 6**, thr 0.8, **poly NMS 8**,
  **vote 9, floor 0.6**, no filter), configs/ens_e09e10_tta4_vote.json (same, both checkpoints, poly 7).
  tmux `r8` (code/launch_r8.sh) waits for e12's post_eval, then runs both end to end (code/e2e_cfg.sh ->
  runs/r8_e2e/{preds,metrics}_<name>.json).
- post_eval.sh now ends with a fuse-6 + voting readout (redecode fuse 6 -> vote_sweep.py over thr x poly NMS with
  v 9 / floor 0.6 -> final/{preds,metrics}_t4f6v.json). Tested on e10 on the pod: setting 0.8 / poly 8, score.py
  F1 0.8127 gF1 0.7494 (same as the local run).
- View-count score exponent in the TTA fusion (common.fuse_views count_pow: score = mean x (views seen / 4)^cp,
  cp 1 = current sum / 4): cp 0.5 / 0.75 / 1 / 1.5 at fuse 6 + vote, thr 0.8, poly 8 -> 0.8137 / 0.8130 / 0.8127 /
  0.8127. At thr 0.8 and cp >= 0.78 only arms seen in all 4 views pass; letting 3-view arms in adds +0.001 = noise.
  Not adopted (default stays 1).
- **Smoke test for a K change** (code/smoke_k16.py, pod CPU): e10's weights in a K = 16 model with the keypoint
  deconv channels interpolated in arc length (common.load_resume; train.py --resume uses it) decode within 0.4-0.5 px
  (median) of the K = 12 polylines on 3 val crops, so a K = 16 fine-tune starts from e10's quality.
- Armed tmux `e14` (code/launch_e14.sh): after the r8 end-to-end checks, **e14_ft_e10_K16_ep12_lr002** = fine-tune of
  e10's epoch-32 weights to K = 16 (e12 recipe: peak lr 0.002, warmup 300, 12 epochs, eval every 6), then post_eval
  (incl. the fuse-6 + vote readout). Hypothesis: K was never climbed; a denser centreline target could cut the
  near misses. Compare with e12 (K 12, same recipe, 16 epochs).
- **e12_ft_e10_ep16_lr002 finished** (3.36 GPU-h shared): in-training evals ep8/16 0.7547/**0.7623** (e10 ep32
  0.7553). Post-processed (local redecode of its cands4.pt + score.py): fuse 10, no vote, thr 0.8, poly 8 0.8072
  (e10 0.8064); fuse 6 + vote 9, poly 8: P 0.853 R 0.775 **F1 0.8121** gF1 0.749 (e10 0.8127). The warm restart
  (48 epochs in total) does not improve on e10 after post-processing -> e10 stays the single model.
- Replaced the r8 / e14 waiters by tmux `r8b` (code/launch_r8b.sh, started 01:02 PST once e12's training had freed
  its share): e2e e10_tta4_vote, e2e ens_e09e10_tta4_vote, then e14 (code/launch_e14.sh).
- **e10_tta4_vote end to end** (code/e2e_cfg.sh: run_predictor.py + configs/e10_tta4_vote.json + score.py):
  P 0.855 R 0.775 **F1 0.8129** gF1 0.750, F1 3-7/8-12/13+ = 0.713/0.787/0.899, chamfer 2.66 px, arm-count MAE 1.63;
  478 crops in 214 s on the shared GPU. **New best** (was e10_tta4_v3_ow 0.8058): +0.007 F1, +0.006 gF1, +0.014 recall
  from post-processing only. Against our pipeline (0.820 / 0.784 / 0.801 / 0.751 / 0.692 / 0.762 / 0.908 / 2.73):
  above on precision, F1, 3-7 and 8-12 arms and chamfer; level on group-macro F1 (0.750 vs 0.751); below on recall
  and 13+ arms. best.json updated.
- **ens_e09e10_tta4_vote end to end** (configs/ens_e09e10_tta4_vote.json, poly NMS 7): P 0.865 R 0.769 **F1 0.8139**
  **gF1 0.755**, 3-7/8-12/13+ = 0.714/0.789/0.899, chamfer 2.65; 413 s (1.9x). +0.001 F1 / +0.005 gF1 over the single
  model; reported next to it, not adopted as best.
- e10 D4 TTA (8 views) with fuse 6 + vote: best 0.8113 (thr 0.75, poly 8) < 4 views 0.8127. Not adopted.
- e13 (zoom-out) in-training eval at its epoch 8: F1 0.7602 (P 0.731 R 0.792) vs e12 0.7547 at the same point.
- e14 (K 16) started 01:13 PST; log confirms "keypoint predictor interpolated K 12 -> 16"; ~0.76 s/it, 5.5 GB.
- Round-8 best: **e10_tta4_vote F1 0.8129** (single model, end to end). Ensemble e09+e10 0.8139 / gF1 0.755 (1.9x).

### Left running at end of round 8 (collect next round)
- tmux `e13` -> **e13_ft_e10_ep16_lr002_zoom15**: iteration 13,900/16,240 at 01:25 PST (~0.75 s/it) -> training ends
  ~01:55, post_eval (now incl. the fuse-6 + vote readout) ~02:40 -> runs/e13.../final/metrics_t4f6v.json. Compare
  with e12 (0.8121 with fuse 6 + vote) overall and on small stars (code/size_diag.py <preds>, star extent < 150 px).
  If better than e10's 0.8127: write configs/e13_tta4_vote.json (copy configs/e10_tta4_vote.json with e13's last.pt
  and the post_eval setting) and run `bash code/e2e_cfg.sh e13_tta4_vote`.
- tmux `r8b` -> **e14_ft_e10_K16_ep12_lr002** (K 16 fine-tune of e10): 12,180 its at ~0.76 s/it from 01:13 -> training
  ends ~03:50 PST (in-training evals at epochs 6 and 12), post_eval ~04:30 -> runs/e14.../final/metrics_t4f6v.json.
  Compare with e12 (K 12, 16 epochs): fuse 10 no vote 0.8072, fuse 6 + vote 0.8121.
- e12's tmux `e12` is finished (post_eval done); runs/e12.../final/ has its readouts.
- My GPU use from 01:13: e13 5.5 GB + e14 5.5 GB = 11.0 GB; e13's post_eval dump adds ~2.9 GB only after its
  training has freed 5.5 GB.

### Next ideas (next round, the last one)
1. Collect e13 and e14; the better of e10 / e13 / e14 with fuse 6 + vote is the frozen single model (e2e_cfg.sh).
   If e13 (zoom-out) and e14 (K 16) both help, there is no time for a combined run; pick the larger gain.
2. Freeze: configs/<best>.json + predictor.py; run the --bench timing (batch 1, 8, 32) once the GPU is quieter.
3. Report the e09 + e10 ensemble (gF1 0.755) as an optional heavier variant.
4. Not worth more time: shape-aware NMS, D4 views, view-count score exponent, fusion beyond 6-8 px, warm restarts,
   ResNeXt-101 64x4d, kp_roi 28, 800 px input.

## Round 9 (2026-11-19, 01:26- PST; orchestrator "round 6", the last)

- Status at start: e13 (zoom-out) iteration 14,000/16,240; e14 (K 16 from e10) iteration 1,000/12,180 (~0.736 s/it,
  ends ~03:50 + post_eval). My GPU use 11.1 GB, yolo_pose 6.5 GB, GPU at 100 %.
- CPU-only analyses (local, pytorch-cu124 env with CUDA_VISIBLE_DEVICES empty, taskset 8 cores) on e10's fuse-6 dumps:
  - **Endpoint bias** (scratch endpt.py, pairs within 16 px): no systematic base or tip offset along the arm
    (median -0.4 px for matched arms), so a fixed base/tip correction cannot help. Near misses (8-16 px, 258 pairs):
    89 tip-truncated (> 10 px short), 30 too long, 105 with base > 10 px off sideways, 104 tip > 10 px off sideways.
  - **Angular gap fill** (scratch gapfill.py): after the normal pass, add sub-threshold candidates (score >= lo) that
    point outwards, sit > 8-12 px from every kept arm and fill an angular gap >= g x 2 pi / n_kept around the
    median base. Every setting is worse: best lo 0.65 / g 0.6 F1 0.8109 vs 0.8127 (lo 0.3: 0.791-0.805). The
    sub-threshold candidates in gaps are mostly false positives (neighbour stars, background). Not adopted.
  - **Ensembles** (code/ens.py fuse 6 + vote 9, offline): e10 + e12 thr 0.8 / poly 7 F1 0.8137 gF1 0.750;
    e09 + e10 + e12 F1 0.8140 gF1 0.753 (thr 0.75: 0.8135 / 0.754). Same as e09 + e10 (0.8139 / 0.755): ensembling
    saturates at ~0.814 whatever the members.
  - Worst few-arm crops (3-7 arms; scratch few.py + viz): blurry small stars against tank glass from 100-150 px
    originals (starseg_lab), where the model predicts 8-11 arms for 5-7 annotated ones; the arms are hard to see
    even by eye. No post-processing fix found.
- Launched tmux `e15` (code/launch_e15.sh): waits for e13's post_eval GPU dump, then **e15_ft_e13_K16_ep6_lr002_zoom15**
  = K 16 fine-tune of e13's weights, zoom-out kept, 6 epochs (~1.3 h), then post_eval. Combines the two open changes in
  the time left; to be killed if e14 shows that K 16 hurts.
- **e13_ft_e10_ep16_lr002_zoom15 finished** (~3.3 GPU-h shared): in-training evals ep8/16 (thr 0.7) F1 0.7602/0.7599,
  gF1 0.7235/0.7275 (e12, same recipe without zoom-out: 0.7547/0.7623, gF1 -/0.7141). Fuse 6 + vote 9 (local redecode
  of its cands4.pt + exact-rule vote_sweep): thr 0.8 / poly 8 P 0.845 R 0.777 F1 0.8096 gF1 0.7525; best F1 thr 0.85 /
  poly 7 P 0.863 R 0.766 **F1 0.8113** gF1 0.750 (e10 0.8127 / 0.749, e12 0.8121). By star size (size_diag, thr 0.85):
  100-150 px F1 0.40 vs e10 0.29 (4 crops), < 100 px still 0.00 (2 crops), 200-250 px 0.777 vs 0.782, 250-300 0.820
  vs 0.826, 300-400 0.896 vs 0.890. Zoom-out helps the few small stars a little and costs a little on the common
  sizes: net zero, not adopted. e10 stays the single model.
- e14 (K 16 from e10) in-training eval at its epoch 6 (thr 0.7): F1 0.7574 gF1 0.712 (e12 at epoch 8 0.7547 / 0.709,
  e13 0.7602 / 0.724): K 16 does not hurt at mid-cycle, so e15 keeps running.
- Offline ensemble e10 + e13 (fuse 6, thr 0.8, poly 7, vote 9): F1 0.8133 gF1 0.750, the same ~0.813-0.814 as every
  other pair.
- **e15_ft_e13_K16_ep6_lr002_zoom15 finished** (~1.3 GPU-h shared): in-training eval ep6 (thr 0.7) F1 0.7629 gF1 0.726
  (best in-training value of any fine-tune). Fuse 6 + vote 9 (local redecode + exact-rule vote_sweep): thr 0.85 / poly 8
  P 0.872 R 0.762 **F1 0.8134** gF1 0.748; neighbours thr 0.85 / poly 7 0.8128, poly 9 0.8124, thr 0.875 0.8115,
  thr 0.8 / poly 8 0.8099. A single peak +0.0007 above e10 (0.8127) with lower group-macro F1 (0.748 vs 0.749) = a tie
  within the +-0.002 setting noise. Not adopted; e10 (one training run, fewer choices) stays the frozen model.
- **e14_ft_e10_K16_ep12_lr002 finished** (~2.6 GPU-h shared; sped up when yolo_pose left the GPU): in-training evals
  ep6/12 (thr 0.7) F1 0.7574/**0.7639** gF1 0.712/0.720, the best in-training F1 of all runs. Fuse 6 + vote 9 (local
  redecode + exact-rule vote_sweep): best thr 0.85 / poly 7 P 0.876 R 0.758 **F1 0.8125** gF1 0.742; thr 0.8 / poly 7-9
  0.8113-0.8114 gF1 0.742-0.745. K 16 gives no gain over K 12 after post-processing and lowers group-macro F1. Not
  adopted. Conclusion: every fine-tune of e10 (warm restart, zoom-out, K 16, both) lands at 0.811-0.813 = e10.
- Timing check (shared GPU, other jobs running; bench_cfg = e10_tta4_vote with mem_frac 0.2, 96 crops): batch 32
  ran out of memory under the cap -> predictor.py now runs the network in chunks of max_chunk = 8 crops (default;
  outputs identical for the batch-4 val runs). Then batch 1 / 8 / 32: 2.27 / 3.10 / 3.02 crops/s, latency p50 444 ms
  (runs/r8_e2e/timing_e10_tta4_vote_shared.json). The final timing should run with mem_frac null.
- Model soups (code/soup.py: uniform weight average of fine-tunes sharing e10's epoch-32 initialisation; one model,
  no extra inference cost): tmux `soup` (code/launch_soup.sh) dumps 4-view candidates of soup(e12, e13),
  soup(e10, e12, e13) and soup(e14, e15) (K 16) for the local fuse-6 + vote readout.
- **Model soups** (local redecode of each soup's 4-view dump, fuse 6, exact-rule vote_sweep with v 9 / floor 0.6;
  F1 / gF1 at thr 0.8 poly 8 unless noted):
  | soup (uniform weight average) | best F1 (setting) | gF1 there | F1 at 0.8 / 8 |
  |---|---|---|---|
  | e10 alone (reference) | 0.8127 (0.8 / 8) | 0.749 | 0.8127 |
  | e10 + e12 | 0.8140 | 0.756 | 0.8140 |
  | e10 + e13 | 0.8147 (0.825 / 8) | 0.752 | 0.8143 |
  | e12 + e13 | 0.8142 (0.85 / 8) | 0.754 | 0.8138 (gF1 0.757) |
  | **e10 + e12 + e13** | **0.8178 (0.825 / 8)** | 0.759 | 0.8162 (0.8 / 7: 0.8166, gF1 0.760) |
  | e14 + e15 (K 16) | 0.8154 | 0.754 | 0.8154 |
  | all 5, heads -> K 12 | 0.8153 | 0.756 | 0.8153 |
  | all 5, heads -> K 16 | 0.8145 (0.825 / 8) | 0.755 | 0.8130 |
  soup(e10, e12, e13) plateau: thr 0.8-0.85 x poly 7-8 = 0.8162-0.8178 (thr 0.75: 0.811, poly 6: 0.814). Averaging
  the weights of fine-tunes that share an initialisation gives +0.004-0.005 F1 and +0.009 gF1 over e10 for no extra
  inference cost, more than any output ensemble (<= 0.814 at 2-3x cost). Mixing K 12 and K 16 heads loses a little.
- **soup3 end to end** (code/e2e_cfg.sh; checkpoint runs/r9_soup/s_e10e12e13.pt):
  - configs/soup3_tta4_vote.json (thr 0.8, poly 7): P 0.842 R **0.790** F1 0.8153 gF1 **0.759**, 3-7/8-12/13+ =
    0.714/0.790/0.903, chamfer 2.66, 478 crops 95 s.
  - **configs/soup3_tta4_vote_t825.json (thr 0.825, poly 8, the plateau centre): P 0.862 R 0.777 F1 0.8174
    gF1 0.758**, 3-7/8-12/13+ = 0.721/0.791/0.902, chamfer 2.66, arm-count MAE 1.60. **New best** (was
    e10_tta4_vote 0.8129 / 0.750); best.json and best_val_preds.json updated. Against our pipeline (0.820 / 0.784 /
    0.801 / 0.751 / 0.692 / 0.762 / 0.908 / 2.73): above on precision, F1, group-macro F1, 3-7 and 8-12 arms and
    chamfer; below on recall (0.777 vs 0.784; the thr 0.8 variant has 0.790) and 13+ arms (0.902 vs 0.908).
- Code: code/soup.py (+ --K head interpolation), launch_soup.sh / launch_soup5.sh / launch_soup2.sh, predictor.py
  max_chunk (default 8), train.py --seed (default 0 = all earlier runs).
- Launched tmux `r9m` (code/launch_r9_members.sh, 03:47 PST, GPU otherwise idle): two more short fine-tunes of e10's
  ep32 as extra soup members, e16_ft_e10_ep5_lr002_s1 (seed 1) and e17_ft_e10_ep5_lr002_zoom15_s2 (seed 2, zoom-out),
  5 epochs each in parallel (~0.565 s/it -> ~04:35), then soup(e10, e12, e13, e16, e17) + 4-view dump.
- **e16_ft_e10_ep5_lr002_s1 / e17_ft_e10_ep5_lr002_zoom15_s2 finished** (5 epochs each, parallel, ~0.8 GPU-h each, no
  separate readout) -> **soup(e10, e12, e13, e16, e17)**: thr 0.8 / poly 8 F1 0.8142 gF1 0.755 (plateau 0.8126-0.8142),
  below soup3 (0.8162-0.8178). The short members sit close to e10 and dilute the two 16-epoch fine-tunes. So the soup
  gain depends on the members, and the spread over soup variants (0.813-0.818) is about as large as soup3's lead
  over e10 (+0.0045 end to end): part of soup3's margin may be selection on val. It is still the best val result,
  with the same inference cost as e10.
- Round-9 best: **soup3_tta4_vote_t825 F1 0.8174 / gF1 0.758 end to end** (single model: weight average of e10, e12, e13).
  Nothing is left running on pose-a (tmux sessions finished).

### Final state (campaign end)
- Frozen candidate: configs/soup3_tta4_vote_t825.json + code/predictor.py, checkpoint
  pose-a:/workspace/pb/methods/keypoint_rcnn/runs/r9_soup/s_e10e12e13.pt (rebuild: code/soup.py on the three last.pt).
  For the common-GPU timing set mem_frac to null; max_chunk 8 keeps batch 32 in memory.
- Simpler fallback: configs/e10_tta4_vote.json (one training run, F1 0.8129 / gF1 0.750).
- Not worth more time: K 16, zoom-out, warm restarts as single models (all 0.811-0.813), output ensembles (<= 0.814),
  angular gap fill, shape-aware NMS, D4 views, ResNeXt-101 64x4d, 800 px input, kp_roi 28.

## Round 10 (2026-11-19): freeze
- Nothing of mine was running in tmux on pose-a at the start (no tmux server; GPU idle), so nothing was stopped.
- Frozen = best.json's soup3_tta4_vote_t825. final/ holds predictor.py (same logic as code/predictor.py; relative
  ckpt resolved against final/), common.py (verbatim copy of code/common.py), config.json (mem_frac null, ckpt
  /workspace/pb/methods/keypoint_rcnn/final/weights/s_e10e12e13.pt), setup_env.sh (uv, CPython 3.11.11, torch
  2.7.1+cu128, torchvision 0.22.1+cu128 and every other venv package pinned to the pose-a versions), README.md,
  val_check.sh, prelim_bench.sh. Weights copied on the pod and locally to final/weights/ (468 MiB, sha256 8485088e...).
- Freeze check (final/val_check.sh; run_predictor.py + score.py, scored with the venv python because the pod's
  system python3 lacks scipy): batch 4 P 0.862 R 0.7767 **F1 0.8171** gF1 0.7575; batch 8 P 0.862 R 0.7769
  **F1 0.8173** gF1 0.7578. best.json 0.8174 / 0.7578: gap 0.0003 / 0.0001 (one TP at batch 4). Batch-4 output has
  the same arm count on every crop as best_val_preds.json, median keypoint difference 0.07 px: float16/cuDNN
  non-determinism, not a code change.
- Preliminary timing (final/prelim_timing.json; 478 val crops per batch size, pose-a RTX A5000, mem_frac null): batch 1
  5.00 crops/s (latency p50 195 ms, p90 220 ms), batch 8 6.21, batch 32 6.26 crops/s. No other GPU process before or
  after (nvidia-smi compute apps empty), peak memory 3.9 GB, mean GPU utilisation 67 %: the GPU was not shared, but the
  pod's CPU quota (7.65 cores) and a host load average of 15-23 make the CPU-side fusion/voting part of the time.
- setup_env.sh tested into a scratch venv on pose-a (VENV=.../venv_setup_test): see below.
  Result: exit 0, `uv pip freeze` identical to the training venv, and the final predictor run from the fresh venv gives
  the same arm count as val_preds_b8.json on the first 16 val crops. Scratch venv deleted afterwards
  (log: final/setup_env_test.log).
- Totals: 63 experiment entries before the freeze (19 training runs incl. smoke and aborted ones), 52.3 GPU-h of
  training logged (shared-GPU wall clock; ~60 h with dumps and inference). Campaign closed; nothing left running.

## Readout step (2026-11-19): single-pass variant and label-free test predictions
- Frozen version unchanged (config.json, soup3, 4 flip views). It is not single-pass, so final/config_single.json =
  config.json with tta_views 1 (the soup network once per crop, no flips) and thresholds re-picked on val by
  final/sweep_single.py (one val forward pass, grid score_thr 0.7-0.9 x poly_nms 7/8/9 x vote off / 9 with floor
  0.5/0.6/0.7; results final/sweep_single.json). Plateau 0.804-0.805; chosen score_thr 0.85, poly_nms 9, vote 9,
  floor 0.6 (was 0.825 / 8 with 4 views). Viterbi decoder, voting and everything else as frozen.
- Single-pass val (run_predictor.py batch 4 + score.py): P 0.8438 R 0.7696 **F1 0.8050** gF1 0.7472,
  F1 3-7/8-12/13+ 0.700/0.775/0.899, median Chamfer 2.69 px (final/val_metrics_single.json). Frozen 4-view: 0.8173.
- Test (label-free test_public, 553 crops, not scored): final/test_preds.json (frozen config, batch 4) and
  final/test_preds_single.json (config_single.json, batch 4). final/val_preds.json = val_preds_b8.json (frozen).

## Readout step (2026-11-19, later): base version for the paper
- The paper reports base performance only (one trained model's weights, one pass per crop; no TTA, ensembles, soups
  or multi-scale). Frozen config.json (soup3 + 4 flip views) and config_single.json (soup once per crop) are not base.
- final/sweep_base.py + sweep_base.sh on pose-a (4 processes x ~2.2 GB GPU, OMP 1): each finished single model run
  once over val, grid score_thr 0.7-0.9 x poly_nms 7/8/9 x vote off / 9 (floor 0.6), scorer's match_arms. Best per
  model: e09 0.7918, e10 0.8002, e12 0.8035, e13 0.8007, e14 0.7993, **e15 0.8056** (thr 0.875, poly 8, vote 9),
  e16 0.8035, e17 0.7946. Top three within ~0.002 (GPU-noise size).
- Base = e15 (runs/e15.../last.pt copied unchanged to final/weights_base/e15_last.pt, sha256 8e2b327d...), config
  final/config_base.json, frozen predictor.py. End to end (run_predictor.py batch 4 + score.py): P 0.8514 R 0.7648
  **F1 0.8058** gF1 0.7497, F1 3-7/8-12/13+ 0.706/0.777/0.895, median Chamfer 2.69 px. fp16 autocast.
- Test (label-free test_public, 553 crops, not scored): final/test_preds_base.json. config.json and final/weights
  unchanged.
