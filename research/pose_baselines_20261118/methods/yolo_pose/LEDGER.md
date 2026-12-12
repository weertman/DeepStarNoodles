# yolo_pose ledger (Ultralytics YOLO26-pose, one arm = one object with K keypoints)

Env on pose-a: `/workspace/pb/methods/yolo_pose/venv` (python 3.11, ultralytics 8.4.215, torch 2.15.0+cu132, scipy).
Note: the pod's system python3 has no scipy, so `harness/score.py` fails there; I run the unchanged scorer with
my venv python (`venv/bin/python harness/score.py ...`). Same code, same numbers.

Code (source of truth `code/`, synced to `/workspace/pb/methods/yolo_pose/code/`):
- `convert.py`: arms -> YOLO pose labels. Keypoints = K points evenly spaced by arc length on `arms_gt` (base->tip),
  all visible; box = arm extent + 6 px pad, min side 12 px. `--grey-ignore` fills ignore polygons grey (train only);
  `--transpose` adds an x<->y transposed copy of each train crop (with flipud+fliplr = all 8 dihedral views, exact boxes).
- `train.py`: thin wrapper over `YOLO.train` (defaults fliplr 0.5, flipud 0.5, degrees 10).
- `predictor.py` + `postproc.py`: common interface; post = score threshold, Chamfer de-dup, optional Chaikin smoothing.
- `sweep.py`: predict val once at conf 0.01, grid over conf x dedup_px x smooth, official score of the best.
- `postproc.py` also holds TTA: `VIEWS`, `view_image`/`unview_points` (dihedral views and the inverse map),
  `fuse_views` (greedy Chamfer clustering across views, one member per view, score = sum/n_views, keypoints
  score-weighted mean) and `is_dup` (optional tip-aware duplicate rule, off by default).
- `sweep_tta.py`: predict all 8 views once (cached as `runs/<exp>/rawviews_*.pkl`), grid over views x merge x kp x conf x dedup.
- `fasteval.py`: cached Chamfer matrices so one post-processing config scores val in ~1 s (matches the scorer exactly).
- `analyze.py`: failure analysis (FN/FP by Chamfer to nearest, arm length, family); `dedup_probe.py`, `dedup_grid.py`.
- `next_after_e002.sh`: round-2 queue (score e002, then continue the better of e001/e002 as e004).

## Round 1 (2026-11-17/18)

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| e001-ep1 | smoke test: e001 after 1 epoch | 0.612 / 0.459 / 0.525 / 0.415 | pipeline works end to end |
| e001 (1st try) | yolo26s-pose K=12 640, cache=ram | killed at epoch 5 by the container OOM killer | pod pose-a is a 50 GB / 7.65-CPU container (cgroup), not 503 GB; cache=ram x2 jobs + neighbour job hit it. Never use cache=ram here. Restarted. |
| e002 (1st try) | yolo26m-pose, cache=ram | aborted by me (same RAM risk) | restarted without cache |

Pod limits learned: `/sys/fs/cgroup/memory.max` = 50 GB, `cpu.max` = 7.65 CPUs shared with keypoint_rcnn; data loading
is CPU-bound (~2.5 it/s per job with two jobs of mine running).
| e001 ep9 | yolo26s K=12 640, checkpoint at epoch 9/40: NMS iou 0.6 / 0.8 / 0.9 vs NMS-free one-to-one head | F1 0.611 / 0.612 / 0.611 vs 0.610 (P 0.75 R 0.52 best) | head/NMS IoU barely matter once Chamfer de-dup (6-8 px) is on; recall is the weak side, especially 3-7-arm crops (R 0.28-0.31) |

Gotcha: in ultralytics 8.4.215 `predict()` defaults to the one-to-many head + NMS (`nms=None` -> AutoBackend end2end=False);
the one-to-one NMS-free head needs `nms=False`. Fixed in predictor.py (`end2end` config key).
| **e001** | yolo26s-pose K=12 640, 40 epochs (2.1 GPU-h on the shared A5000); NMS iou 0.7, conf 0.15, dedup 8 px | **0.849 / 0.714 / 0.776 / 0.698**; 3-7: 0.637, 8-12: 0.734, 13+: 0.891; Chamfer median 2.67 px | best so far. Common interface (`run_predictor.py`) reproduces 0.7758 at ~38 crops/s. |
| e001-e2e | same weights, NMS-free one-to-one head, conf 0.10, dedup 8 | 0.843 / 0.718 / 0.776 / 0.698 | tie with NMS head |

Observations after round 1:
- Within 0.025 F1 of our pipeline (0.801) and better Chamfer (2.67 vs 2.73 px). Recall (0.71) is the gap; the
  3-7-arm stratum (mostly `starseg` field crops) is weakest. Pose mAP was still rising at epoch 40 (0.703 mAP50 P).
- Chamfer dedup 8 px was the top of the grid -> extend to 10-12 px next round. Smoothing gives nothing.
- Two of my sweep processes vanished once without an error or OOM record (after the raw-predict stage); reran with
  `echo EXIT $?` appended to the log and they completed.

Running / queued at the end of round 1 (tmux on pose-a, each starts when the previous ends):
- `yp_q_e002` -> e002: yolo26m-pose, K=12, 640, batch 8, 30 epochs, cache=disk, same data as e001 (started 01:41 PST, ~5.2 min/epoch, ETA ~04:20 PST).
- `yp_q_e003` -> e003: yolo26s-pose like e001 but WITHOUT ignore grey-out (`datasets/k12_T`), 30 epochs (grey-out ablation:
  greying removes neighbour stars as negatives, which may cost precision on val crops that contain neighbours).
Next round: collect e002/e003 with `code/sweep.py --exp <id> --end2end 0 --iou 0.7 --dedup 0,6,8,10,12`.
Datasets ready: `datasets/k8_gi_T`, `datasets/k17_gi_T` (K ablation), `datasets/k12_T` (no grey).

## Round 2 (2026-11-18, 02:09-05:40 PST)

Failure analysis of e001 (`code/analyze.py`, val, conf 0.15 dedup 8): 1377 FN / 610 FP of 4801 GT arms.
- 1033 of the 1377 missed arms have a raw candidate within 8 px, mostly scored < 0.05: the model localizes them but
  scores them low -> calibration / ranking, not localization, limits recall.
- Short arms are missed most (< 40 px: 73 % missed; 40-80 px: 47 %; > 120 px: 15 %). `starseg`/`starseg_lab` crops
  (blurry, side views, arms packed parallel within a few px) carry most errors (F1 0.74/0.75 vs 0.89 `arm_pit`).
- 3 val crops have a tiny star (extent < 128 px in a letterboxed frame): all arms missed. The 18 val crops with
  ignore polygons score badly (tp 53 fp 34 fn 100): the model also traces neighbour stars.
- Near-miss FPs (8-14 px Chamfer to a GT arm, 331): length errors either way and parallel offsets of ~10 px.

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| e001-tta (sweep tta_a) | e001 + TTA, views x merge {4,6,8} (fast evaluator) | x1 0.7756, x2 0.786, x4 0.790, x8 0.790 | TTA works: fusing views calibrates scores |
| e001-tta8 | 8 dihedral views, merge 4, conf 0.10, dedup 8 (official scorer) | 0.840 / 0.746 / 0.790 / 0.716 | x8 = x4, so use x4 (half the cost) |
| e001-tta_b | x4/x8, merge 3/4/5, kp mean/top/median, conf 0.06-0.16, dedup 7-12 | best 0.7905 (x4, merge 5, mean, conf 0.12, dedup 7) | all within 0.003; score-weighted mean keypoints best; post-processing is saturated |
| dedup rule | tip-aware duplicate rule (dup if Chamfer < hard, or < px and tips < t) | best 0.7908 vs 0.7899 | noise; not adopted. A perfect de-dup would give R 0.770 at P ~0.835 (upper bound ~0.80) |
| **e001-tta4** | e001, 4 flip views, merge 4, mean, conf 0.10, dedup 8, via `run_predictor.py` | **0.835 / 0.750 / 0.7905 / 0.719**; 3-7 0.665, 8-12 0.752, 13+ 0.897; Chamfer 2.65 px | best; 4 crops/s on the contended pod (~4x the single-view cost) |

| e001-s800 | e001 weights, inference at 800 px (upsampled), x1 / x4 | 0.759 / 0.774 | worse than 640 |
| e001-ms | fuse 640 + 800 px predictions (x2 / x4 views each) | 0.782 / 0.786 | scale TTA hurts; flips only. Resolution does not look like the bottleneck, so the queued 832-px run (e005) was dropped |

The 18 val crops with ignore polygons are mostly whole-tank frames where the annotated star is barely visible
(edge-on at the tank wall) and a fully visible neighbour is under an ignore polygon: an annotation quirk the
model cannot resolve from pixels; e003 (no grey-out) may still reduce FPs there, low priority.

New encoding (convert.py `--box-from 0.4`, dataset `datasets/k12_gi_T_d40`, same images via symlinks): the box
covers only the distal 60 % of the arm (keypoints still span base -> tip). Hypothesis: arms of one disc then have
well-separated boxes, so YOLO's box-IoU-based assignment and score targets stop competing in the shared disc
region, which should raise the scores of real arms that are now found but scored < 0.05. Smoke test runs.

| e002 | yolo26m-pose, K=12 640, batch 8, 30 epochs (3.3 h on the shared GPU), single view, conf 0.15, dedup 8 | 0.846 / 0.715 / 0.775 / 0.694 | ties e001 (0.7756); m adds nothing at this schedule |
| e002-tta4 | e002 + 4 flip views, merge 5, conf 0.12, dedup 9 | 0.850 / 0.736 / 0.788 / 0.708 | below e001-tta4 |
| ens e001+e002 | both models x 4 flips fused (fast evaluator) | 0.855 / 0.740 / 0.793 / 0.717 | +0.0025 for 2x cost and two models: not adopted |

End of round 2: best stays **e001-tta4 (F1 0.7905)**, single-view best e001 (0.7756). Target 0.801.
Lessons: flip TTA is the one clear gain (+0.015); post-processing, scale TTA and the m model do not move F1.
The remaining levers are training-side (schedule length; the box encoding e006).

Queue (tmux on pose-a, `code/queue_r2.sh`, session `yp_q_r2`, then `yp_q_e003`):
1. e002 finishes -> single-view sweep (`logs/sw_e002_nms0.7.log`, `runs/e002/metrics_final_nms0.7.json`)
2. e006: e001 recipe with distal boxes (d40), 40 epochs (`logs/e006.log`)
3. e004: continue the better of e001/e002 (single view) at AdamW lr0 1e-3 (40-50 epochs; choice in `logs/e004_choice.txt`)
4. e003: no grey-out, now 40 epochs to match e001 (`logs/e003.log`)
Status at 05:25 PST: e002 done and scored; e006 started ~05:10 (epoch 1 pose mAP50 0.217 vs e001's 0.351 at
epoch 1; box metrics are not comparable), ETA ~07:30-08:00 PST; e004 (e001 continued 50 epochs, chosen because
e002 0.7751 <= 0.7756) then ~3 h more; e003 after that.
Next round: score e006 with `code/sweep.py --exp e006 --end2end 0 --iou 0.7 --dedup 0,6,8,10 --tag final_nms0.7`
then `code/sweep_tta.py --exp e006 --tag tta4 --tta 4 --merge 4,5 --confs 0.06,0.08,0.1,0.12,0.14,0.16,0.2 --dedup 7,8,9`
(note: NMS on distal boxes may need a higher/lower iou; try --iou 0.5/0.9 too). Same for e004 when done.

## Round 3 (2026-11-18, 05:21 PST -)

Start: e006 (distal boxes d40, 40 epochs) at epoch 3, ~5 min/epoch on the contended pod (load ~26 on 7.65 CPUs:
keypoint_rcnn runs 3 trainings), ETA ~08:35 PST. GPU 15 GB used in total, mine 6.2 GB. A second job of mine would
only split the same CPU, so nothing runs in parallel.

Visual failure review (`code/overlay.py <preds> <dir>`, left GT green=matched / magenta=missed, right pred
cyan=matched / red=FP; e001-tta4): the worst 3-7-arm crops are whole-tank `starseg` frames (letterboxed) where the
annotated star is a barely visible one and the model traces the obvious neighbour, plus blurry `starseg_lab`
side views. Mid-quality crops (F1 ~0.5) miss short stubby arms folded next to the disc while the long arms are
found. Neither is a post-processing problem.

`code/snap_eval.sh <exp> <epoch>`: copies last.pt at a given epoch and runs the single-view sweep, to compare an
in-progress run with e001 at the same epoch (e001 ep9: F1 0.611, P 0.722 R 0.530, NMS 0.6).

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| e006-ep9 | e006 (distal boxes d40) snapshot at epoch 9, single view, NMS 0.7, conf 0.05, dedup 10 | 0.687 / 0.624 / 0.654 / 0.561 | vs e001 at epoch 9: 0.722 / 0.530 / 0.611 / 0.490. +0.043 F1, recall up in every arm-length bin (`code/recall_by_len.py`: <40 px 0.21 vs 0.12, 40-80 0.43 vs 0.34, 80-120 0.70 vs 0.59, >120 0.75 vs 0.67). The box encoding helps assignment, as hypothesised. |

Queue change (06:05 PST): `code/train.py` now honours `overrides/<exp>.json` (replaces exp/model/data/kw, logged
in train_args.json). `overrides/e004.json` redirects the queued e004 (continue e001, 50 epochs) to **e007**:
continue e006 best.pt for 50 epochs (AdamW lr0 1e-3, warmup 0.5, close_mosaic 10, d40 data). Its log is still
`logs/e004.log` (and `logs/e004_choice.txt` still says e001; ignore it). e003 (no grey-out, full boxes) stays queued after it.
`code/post_e006.sh` (tmux `yp_post_e006`) scores e006 when it ends: single-view sweep, then x4 TTA sweep.
`overrides/e003.json` redirects the queued e003 (no grey-out, full boxes) to **e008**: boxes around the distal 40 %
(`datasets/k12_gi_T_d60`, convert.py `--box-from 0.6`), e006 recipe, 40 epochs from COCO-pose. Log: `logs/e003.log`.
The grey-out ablation is dropped (old encoding; the 18 ignore-polygon val crops are an annotation quirk).

### Round 3, retry (orchestrator round 2 "try again", 2026-11-18 13:06 PST -)

State found at 13:06: e006 and e007 finished and e006 scored (by the post_e006 tmux), e008 (d60) at epoch 32/40.
Gotcha: `queue_after.sh` (the old e003 queue that ran e008) never writes `EXIT` to its log; I appended it by hand to
`logs/e003.log` so `queue_r3.sh` could proceed.

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| e006 | distal-60% boxes (d40), 40 epochs, single view, conf 0.10, dedup 8 | 0.843 / 0.703 / 0.767 / 0.680 | early lead (ep9) did not hold: below e001 (0.7756) |
| e006-tta4 | + 4 flips, merge 4, conf 0.08, dedup 7 | 0.844 / 0.735 / 0.786 / 0.705 | below e001-tta4 |
| e007 | e006 continued 50 epochs (AdamW lr0 1e-3, warmup 0.5, close_mosaic 10) | 0.836 / 0.724 / 0.776 / 0.698 | +0.009 from longer training: the continuation recipe works -> apply it to e001 (e009) |
| e007-tta4 | + 4 flips, merge 4, conf 0.08, dedup 8 | 0.831 / 0.741 / 0.784 / 0.707 | TTA gain smaller than for e001 |
| e008 | distal-40% boxes (d60), 40 epochs, single view, conf 0.05, dedup 10 | 0.812 / 0.721 / 0.764 / 0.682 | worse; the box axis is monotone: full boxes best at convergence. Distal boxes dropped. |
| e008-tta4 | + 4 flips, conf 0.06, dedup 7 | 0.852 / 0.719 / 0.780 / 0.691 | |
| ens e001+e007 | 8 members, merge 4, conf 0.08, dedup 7 (fast evaluator) | 0.823 / 0.763 / 0.792 / 0.719 | +0.002; ensembles saturate at ~0.793 (also e001+e002+e007: 0.7927). Not adopted. |

Queue now (tmux on pose-a):
- `yp_q_r3` (`code/queue_r3.sh`): e009 = e001 best.pt continued 50 epochs (AdamW lr0 1e-3, warmup 0.5, close_mosaic 10,
  full boxes `datasets/k12_gi_T`; choice logged in `logs/e009_choice.txt`), started ~13:45 PST, ~3.5 min/epoch -> ETA ~16:45 PST;
  then single-view sweep (`logs/sw_e009_nms0.7.log`, `runs/e009/metrics_final_nms0.7.json`) and x4 TTA sweep
  (`logs/sw_e009_tta4.log`, `runs/e009/metrics_tta4.json`).
- `yp_q_r3b` (`code/queue_r3b.sh`): after e009's TTA sweep, e010 = e001 best.pt fine-tuned at imgsz 896 (upsampled), batch 8,
  30 epochs; scored at 896 (`logs/sw_e010_*.log`). Hypothesis: trained resolution (not inference-only upsampling) helps short
  and tightly packed arms.

Post-processing probes on e001 x4 fused candidates (fast evaluator, val; both kept in code/, neither adopted):
- `center_probe.py`: rescoring by the distance of an arm's base from the disc centre (score-weighted median of confident
  bases, normalised by median arm length). Near-GT and other candidates have the same distance distribution in every score
  band (median d/L 0.19 vs 0.20 at score < 0.05), so the feature carries no signal; best grid point 0.7937 vs 0.7902
  baseline is a 216-config search on val = noise. Not adopted.
- `length_probe.py`: length-dependent threshold (short arms have small boxes, so maybe lower IoU-based scores). Short
  candidates are in fact the *least* precise at every score (frac near-GT 0.31 at <40 px vs 0.41 at 80-120 px for scores
  < 0.05); best 0.7916 vs 0.7902. Not adopted.
Conclusion: below score 0.1 only 30-50 % of candidates are real arms whatever their geometry, so the ranking itself has to
improve; that is training-side.

Queue change (14:00 PST): new `convert.py --rotate-copy` (one extra copy per train image and per transposed copy, rotated
by a random 15-75 deg angle, grey corners, arms cut at the frame edge, tight boxes recomputed from the rotated arm; label
overlays checked by eye). Dataset `datasets/k12_gi_TR` (16,248 train images) built in tmux `yp_convTR` (`logs/convert_TR.log`).
`yp_q_r3b` (`code/queue_r3b.sh`) restarted: after e009 is scored it runs **e011** (e001 best.pt continued 25 epochs on
k12_gi_TR = the same number of iterations as e009, so e011 vs e009 isolates the rotated copies), scores it, then **e010**
(896 px fine-tune). Deleted the unused `.npy` caches of `datasets/k12_gi_T_d40/_d60` (13 GB) to make room.
`yp_snap_e009` (`code/snap_eval.sh e009 26`) scores e009's epoch-26 snapshot (`logs/sw_e009_ep26.log`).

| e009-ep26 | e009 snapshot at epoch 26/50 (lr still high, mosaic on), single view | 0.819 / 0.699 / 0.754 / 0.677 | mid-schedule dip after the lr restart (pose mAP50 0.645 at ep1 -> 0.68 at ep14, e001 final 0.703); final e009 decides |

End of this round (15:50 PST): best unchanged, **e001-tta4 (F1 0.7905)**; single view e001 (0.7756).
Still running on pose-a (collect next round):
- `yp_q_r3`: e009 training, epoch ~27/50 at 15:50, ~4.3 min/epoch -> ends ~17:30 PST; then `logs/sw_e009_nms0.7.log` /
  `runs/e009/metrics_final_nms0.7.json` and `logs/sw_e009_tta4.log` / `runs/e009/metrics_tta4.json` are written automatically.
- `yp_q_r3b`: then e011 (rotated copies, 25 epochs, ~4 h at the current contention: 16,248 imgs/epoch), auto-scored
  (`logs/sw_e011_*.log`), then e010 (896 px, 30 epochs), auto-scored (`logs/sw_e010_*.log`).
To collect: `grep OFFICIAL logs/sw_e0{09,11,10}_*.log`, then append to results.jsonl, and if one beats 0.7905 with TTA,
write its `runs/<exp>/cfg_tta4.json` to configs/ and best.json and confirm with harness/run_predictor.py.
Next ideas if continuation/rotation/resolution do not lift F1 past ~0.80: loss gains (pose 12->24, cls 0.5->1.0),
mosaic off / smaller scale jitter, K 8 vs 17 (datasets ready), yolo26m on a long schedule.

## Round 4 of the campaign (orchestrator round 3, 2026-11-18 15:44 PST -)

Start: e009 at epoch 30/50 (~4.2 min/epoch, ETA ~17:10 PST). Replaced the waiting `yp_q_r3b` queue with
`code/queue_r4.sh` (tmux `yp_q_r4`): after e009's single-view sweep it runs e012 (below), then e011 (rotated copies) and
e010 (896 px), both continued from the better of e001/e009 (`logs/e011_choice.txt`), each auto-scored.

Mechanism found (reading ultralytics 8.4.215 `utils/tal.py` PoseTaskAlignedAssigner): the YOLO26 pose assigner picks
positives and sets the soft classification (score) targets from keypoint **OKS**, with sigma = 1/K = 0.083 per keypoint and
scale = 0.53 x GT box area. So the score target of an arm with a given pixel error falls with its box area: short arms
(and, less so, axis-aligned thin-box arms) get low targets even when their keypoints are within a few px. Our scorer's
tolerance is absolute (8 px Chamfer). `code/oks_probe.py` on e001 (single view, val): median best score of a within-8-px
candidate per GT arm = 0.04-0.08 for arms < 40 px, 0.17-0.23 for 40-80 px, 0.58-0.66 for 80-120 px, 0.64-0.81 for > 120 px;
within a length bin, higher box fill (diagonal arms) scores higher (> 120 px: 0.64 -> 0.81). Consistent with the
round-2 finding that missed arms are localised but scored low, and that short arms are missed most.
Fix inside the tool: `kpt_oks_sigmas` in the dataset YAML (read by the pose trainer, loss, assigner and validator).
With sigma 0.2 a 4-px error gives OKS ~0.9 for a 30-px arm (0.54 at 0.083), ~0.98 for a 150-px arm (0.91).

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| e012 (b8 try) | e012 at batch 8 next to e009 to use the idle time | aborted after 0.4 epoch | same it/s as batch 16 (per-iteration overhead bound on the shared GPU), so half the throughput: 6.7 h. Requeued at batch 16 after e009 |

e012 (queued first after e009): e001 best.pt continued 50 epochs, identical to e009 except `datasets/k12_gi_T_s20/data.yaml`
(same images/labels, `kpt_oks_sigmas: 0.2 x 12`) and pose gain 24 (12; partly offsets the weaker keypoint-loss gradient at
larger sigma, the RLE term is unaffected). e012 vs e009 tests the OKS scale. Note: ultralytics' val mAP (best.pt selection)
also uses the new sigmas.
| e009 | e001 best.pt continued 50 epochs (AdamW lr0 1e-3, warmup 0.5, close_mosaic 10, full boxes), single view, conf 0.15, dedup 10 | 0.840 / 0.726 / 0.778 / 0.709; 3-7 0.659, 8-12 0.739, 13+ 0.884; Chamfer 2.61 | +0.003 F1, +0.011 gmF1 over e001 (3.44 h) |
| **e009-tta4** | + 4 flips, merge 4, mean, conf 0.10, dedup 8 | **0.831 / 0.767 / 0.798 / 0.733**; 3-7 0.677, 8-12 0.762, 13+ 0.901; Chamfer 2.59 | **new best** (+0.007). `run_predictor.py` with `configs/e009_tta4.json` reproduces 0.7974 (99.6 s for 478 crops, ~4.8 crops/s, contended) |
| e009-tta8 / ensembles | x8 views; e009+e007; e009+e001 (fast evaluator) | 0.796 / 0.797 / 0.798 | no gain; x4 single model stays |

Box mAP50 (sigma-independent, uses the score ranking) of e012 vs e009 in the first epochs: 0.809/0.812/0.811/0.822/0.829
vs 0.798/0.794/0.792/0.795/0.811 (mAP50-95 about equal): an early sign that the lenient OKS ranks real arms better.

Gating added (`code/train.py`): a file `overrides/<exp>.gate` makes a queued train.py wait until a watcher removes it
(after writing `overrides/<exp>.json` or not). `code/decide_after_e012.sh` (tmux `yp_dec12`) waits for e012's single-view
sweep: if e012 >= 0.7814 (e009 + 0.003), the queued e011 (rotated copies, `datasets/k12_gi_TR_s20`) and e010 (896 px,
`datasets/k12_gi_T_s20`) continue from e012 best.pt with sigma 0.2 and pose 24; otherwise they run as queued (from e009,
default sigmas). Decision written to `logs/e012_decision.txt`.
Snapshots: `yp_snap12a` / `yp_snap12b` score e012 at epochs 20 and 26 (`logs/sw_e012_ep20.log`, `logs/sw_e012_ep26.log`;
compare ep26 with e009-ep26 F1 0.754).
| e012-ep20 | e012 snapshot at epoch 20/50, single view | 0.804 / 0.711 / 0.755 / 0.678; 3-7 0.611; Chamfer 2.81 | vs e009-ep26 (0.819 / 0.699 / 0.754 / 0.677, Chamfer 2.68): same F1 six epochs earlier, recall up, precision and Chamfer worse (lenient OKS loosens keypoints). Box mAP50 per epoch 0.848 vs 0.830 at ep20. Wait for the final |

End of this round (19:00 PST): best **e009-tta4, F1 0.7974** (run_predictor), gmF1 0.733; single view e009 0.7784. Target 0.801.
Recall by GT length (e009-tta4): < 40 px 0.37, 40-80 0.62, 80-120 0.83, > 120 0.87 (e001 single view 0.27/0.53/0.78/0.84).
Still running on pose-a (collect next round):
- `yp_q_r4` (`code/queue_r4.sh`): e012 training (epoch ~22/50 at 19:00, 3.5-5 min/epoch -> ends ~21:00 PST), then
  `logs/sw_e012_nms0.7.log` / `runs/e012/metrics_final_nms0.7.json`, then (tmux `yp_tta_e012`) `logs/sw_e012_tta4.log` /
  `runs/e012/metrics_tta4.json`; then e011 (25 epochs on the x4 rotated set, ~3.5-4.5 h) and e010 (896 px, 30 epochs), each
  auto-scored (`logs/sw_e011_*.log`, `logs/sw_e010_*.log`). How e011/e010 train is decided by `yp_dec12` (see above;
  `logs/e012_decision.txt`, `overrides/e011.json`/`e010.json` if e012 won).
- `yp_snap12b`: e012 epoch-26 snapshot -> `logs/sw_e012_ep26.log` (direct comparison with e009-ep26 0.7541).
To collect: `grep OFFICIAL logs/sw_e012_*.log logs/sw_e011_*.log logs/sw_e010_*.log`; confirm a new TTA best with
harness/run_predictor.py and `runs/<exp>/cfg_tta4.json`, copy the cfg to configs/, update best.json.
Next ideas: if sigma 0.2 helps, try sigma 0.3 / pose gain 12 vs 24 (Chamfer cost), and square boxes (box area ~ L^2 for
every orientation, so OKS no longer depends on arm direction; needs NMS iou ~0.9); if not, yolo26m on a long schedule,
K 8 vs 17 (datasets ready), mosaic off.

## Round 5 of the campaign (orchestrator round 4, 2026-11-18 19:00 PST -)

Start: e012 at epoch 24/50 (3.4-4.6 min/epoch, contended), snapshot ep26 queued.

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| e012-ep26 | e012 (sigma 0.2, pose 24) snapshot at epoch 26/50, single view, conf **0.40**, dedup 8 | 0.849 / 0.701 / 0.768 / 0.689; Chamfer 2.72 | **+0.014** over e009-ep26 (0.754) at the same epoch. Scores are higher overall (best conf 0.40 vs 0.15) |
| e012-ep26-tta4 | + 4 flips, merge 5, conf 0.25, dedup 8 (conf grid widened to 0.1-0.55) | 0.827 / 0.737 / 0.779 / 0.711; Chamfer 2.62 | TTA +0.011 (e009 final +0.019): part of TTA's calibration gain overlaps with the lenient OKS |
| ens e009 + e012-ep26 | 4 flips each, merge 5, conf 0.22 (fast evaluator) | 0.861 / 0.730 / 0.790 / 0.712 | below e009-tta4 alone (0.797): mixed score scales + immature snapshot; retry with the final |

Mechanism check (`code/oks_probe.py`, single view; median best score of a within-8-px candidate per GT arm, by length):
e009 0.04-0.09 (< 40 px) / 0.20-0.26 (40-80) / 0.62-0.71 (80-120) / 0.67-0.82 (> 120);
e012-ep26 0.11-0.21 / 0.49-0.56 / 0.89-0.92 / 0.91-0.96. Short arms gain most (x2-2.5), as predicted; long arms
saturate near 1, which costs ranking resolution among long-arm candidates (precision).
Gotcha: the queued TTA sweeps (`queue_r4.sh`: `--confs 0.06-0.2`) are too low for sigma-0.2 models; rerun them from the
cached raw views (`sweep_tta.py --cache runs/<exp>/rawviews_best_640_0.7_0.01.pkl --confs 0.1,...,0.55`).
Datasets `k12_gi_T_s35` / `k12_gi_TR_s35` (yaml only, sigma 0.35) prepared for a sigma follow-up.

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| e012 | e001 continued 50 epochs like e009, sigma 0.2, pose 24; single view, conf 0.45, dedup 6 | 0.866 / 0.720 / **0.786** / 0.712; 3-7 0.660, 8-12 0.745, 13+ 0.896; Chamfer 2.63 | best single view (+0.008 over e009). `yp_dec12` therefore sent e011 down the sigma-0.2 branch (`logs/e012_decision.txt`) |
| **e012-tta4** | + 4 flips, merge 5, mean, conf 0.30, dedup 7 (wide conf grid, `logs/sw_e012_tta4w.log`) | sweep 0.845 / 0.757 / 0.7986 / 0.734; **run_predictor 0.844 / 0.756 / 0.7978 / 0.733**, Chamfer 2.60 | ties e009-tta4 (0.7974); adopted as best by a hair (better single view, higher precision). `configs/e012_tta4.json` |
| e012-tta8 | 8 views, merge 4, conf 0.25 (fast evaluator) | 0.844 / 0.762 / 0.8007 / 0.732 | +0.002 at 2x cost, grid noise; not adopted |
| ens e009+e012 | 4 flips each, merge 5, conf 0.22 (fast evaluator) | 0.852 / 0.754 / 0.7997 / 0.732 | +0.001; not adopted |

What sigma 0.2 really changed (`code/recall_by_len.py`, `code/miss_diff.py`, single view at each model's best conf):
- The gain is **precision** (0.866 vs 0.840), not short-arm recall: recall < 40 px 0.26 (e009 0.29), 40-80 0.57 (0.56),
  80-120 0.79 (0.79), > 120 0.83 (0.85). The scores of short arms do rise x2-2.5, but so do all scores (conf 0.45 vs 0.15).
- e012 loses 79 long arms (> 120 px) that e009 finds (e009 loses 49 that e012 finds); 53 of the 79 are near misses (nearest
  e012 candidate 8-12 px), median base error 11.5 px and tip error 8.6 px: **looser keypoints**. Training confirms it:
  final RLE loss 3.69 vs 2.80 for e009. Why: the OKS keypoint loss gradient scales with 1/sigma^2, so sigma 0.2 makes it
  5.8x weaker; pose gain 24 (2x) only partly offset that.
- TTA's calibration gain overlaps with the lenient OKS (+0.013 vs +0.019), so with TTA the two models tie at ~0.798.
Single-view conclusion: keep the lenient score targets, restore the keypoint gradient (but see the geometry probe below).

Queue changes (tmux on pose-a):
- `yp_q_r4` (queue_r4.sh) now runs **e011**: e012 best.pt continued 25 epochs on the x4 rotated set with sigma 0.2, pose 24
  (`overrides/e011.json` from yp_dec12; `datasets/k12_gi_TR_s20`), started 20:50 PST, ~6 min/epoch -> ends ~23:30 PST;
  auto single-view sweep `logs/sw_e011_nms0.7.log`, then `yp_tta_e011` (narrow conf grid).
- Geometry probe (`code/geom_swap.py`, fast evaluator): e012 x4 ranking with the keypoints of the nearest e009 x4 candidate
  swapped in gives 0.7965 vs 0.7988 unswapped, so after TTA fusion e012's geometry is not worse; the looser keypoints cost
  only single view. The ~0.80 ceiling of both models with TTA is **ranking** (hard blurry/starseg crops, short arms), so a
  pose-gain-60 run (planned first: e012 with pose 60) was dropped in favour of more capacity.
- The e010 slot (896 px) is redirected by `overrides/e010.json` (= `configs/override_e010_to_e013.json`) to **e013**:
  **yolo26m** (e002 best.pt: m, 30 epochs, default sigma, whose pose mAP50 0.707 at epoch 30 was still rising and above
  e001's 0.703 at 40) continued 40 epochs on the e012 recipe (sigma 0.2, pose 24, AdamW 1e-3, close_mosaic 10), batch 8
  (as e002, GPU share). e013 vs e012 = m vs s on the same recipe. Log `logs/e010.log` (train.py logs the override),
  weights `runs/e013/`. ~5 min/epoch -> ~3.5 h after e011 -> ends ~03:00-03:30 PST. The 896-px run is dropped
  (inference upsampling hurt; ~7 h at batch 8 would not fit the remaining rounds).
- `yp_post_r5` (`code/post_r5.sh`): reruns e011's TTA sweep from the cached raw views with confs 0.15-0.6 (`logs/sw_e011_tta4w.log`,
  `runs/e011/metrics_tta4w.json`), then scores e013 single view (`logs/sw_e013_nms0.7.log`) and x4 (`logs/sw_e013_tta4w.log`).
  queue_r4.sh's own e010 sweeps fail harmlessly (no runs/e010).
To collect: `grep OFFICIAL logs/sw_e011_*.log logs/sw_e013_*.log`; confirm a TTA best with run_predictor and
`runs/<exp>/cfg_tta4w.json`; copy it to configs/, update best.json.
Next ideas: whichever of e011 (rotated copies) / e013 (m) wins, combine (m on the rotated set) if time allows; pose gain 60
with sigma 0.2 (single-view keypoints); per-keypoint sigmas (stricter at the base, where errors are largest).

End of this round (21:20 PST): best **e012-tta4, F1 0.7978** (run_predictor; ties e009-tta4 0.7974), gmF1 0.733; best single
view e012 0.786. Target 0.801. Status at 21:17 PST: e011 at epoch 4/25 (~5.6 min/epoch, box mAP50 0.838 at epoch 3), ends
~23:15 PST, then e013 (yolo26m, 40 epochs at batch 8) starts automatically, ends ~03:00-03:30 PST. All scoring is automatic
(`yp_q_r4`, `yp_tta_e011`, `yp_post_r5`); collect with `grep OFFICIAL logs/sw_e011_*.log logs/sw_e013_*.log` (use the
`tta4w` lines for sigma-0.2 models; the `tta4` ones use a too-low conf grid).

## Round 6 of the campaign (orchestrator round 5, 2026-11-18 21:17 PST -)

Start: e011 at epoch 4/25 (~6.4 min/epoch under contention -> ends ~23:40 PST), e013 queued after it.

Rotation TTA (`postproc.py`: views `("r", angle, mirror)` rotate the crop about its centre into a 768 x 768 grey canvas,
predictor scales imgsz with the canvas so the pixel scale stays 1.25; `code/sweep_rot.py`, `code/rot_probe.py`,
`code/view_probe.py`; round trip of the point maps checked to 0.02 px):

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| e012-rot45 (probe) | single view rotated 45 deg (768 canvas), fast evaluator | 0.837 / 0.601 / 0.700 / 0.573 | rotation itself is far out of distribution for e012 (trained with degrees 10): 10 deg 0.782, 45 deg 0.700 |
| e012-f2r2 | identity + mirror + both rotated 45 deg, merge 5 | 0.835 / 0.733 / 0.780 / - | worse than 4 flips (0.799); f4r4 0.783. Rotation TTA dropped for e012 (retry on e011, trained on rotated copies) |
| **e012-canvas768-0deg (probe)** | the crop unrotated in the centre of a 768 grey canvas, imgsz 960 (same 1.25 scale) | 0.852 / 0.744 / **0.795** / 0.723 | **+0.009 single view over the plain crop (0.786)**: the grey border itself helps. (A canvas-512 control in rot_probe was buggy: canvas default bound at import; fixed) |

Grey-border padding (`predictor.py` option `pad`: 114-grey border of `pad` px on every side, imgsz grows with it so the
pixel scale stays imgsz/512 = 1.25, keypoints shifted back; `sweep_tta.py --pad`; caches `rawviews_*_pad<p>.pkl`):

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| e012-pad32 | single view / x4 flips (official) | 0.830 / 0.762 / 0.794 / 0.731 ; 0.851 / 0.764 / 0.805 / 0.738 | |
| e012-pad64 | single view / x4 flips merge 5 conf 0.35 dedup 6 (official) | 0.855 / 0.751 / **0.800** / 0.732 ; 0.857 / 0.765 / **0.808** / 0.738 | single view +0.014, x4 +0.010 |
| e012-pad128 | single view / x4 (official) | 0.834 / 0.760 / 0.795 / 0.727 ; 0.877 / 0.747 / 0.807 / 0.734 | |
| e012-pad192 | single view / x4 (official) | 0.845 / 0.759 / 0.799 / 0.733 ; 0.866 / 0.753 / 0.806 / 0.733 | flat from 32 to 192 px; 64 chosen |
| **e012-pad64-tta8** | 8 dihedral views, merge 6, conf 0.35, dedup 7 (sweep official rescore) | **0.866 / 0.764 / 0.812 / 0.743**; 3-7 / 8-12 / 13+ in metrics; Chamfer 2.56 | **beats the target F1 0.801** (gmF1 0.743 vs 0.751). Unpadded x8 gained +0.002 over x4, padded +0.004 |
| e009-pad64 | e009 single / x4 (conf grid floor 0.15 hit) | 0.855 / 0.738 / 0.793 / 0.719 ; 0.859 / 0.746 / 0.798 / 0.726 | single view +0.014 for e009 too: the effect is not model-specific |
| e012-pad64 imgsz 576 / 704 / 768 | single view at other pixel scales (fast evaluator + official) | 0.791 / 0.782 / 0.785 | 640 (scale 1.25) stays best; padding does not change the scale optimum |

Where the border helps (`code/border_probe.py`, single view): NOT arms at the crop edge (only 33 of 4,801 GT tips lie within
16 px of the edge, recall unchanged); the gain is in short arms: recall < 40 px 0.29 -> 0.36, 40-80 px 0.59 -> 0.65,
80-120 0.80 -> 0.83, > 120 0.83 -> 0.84 (pad 128). Likely a context effect: most training epochs use mosaic (stars at
mixed scale with grey fill), so a star with a grey surround is closer to the training distribution, and YOLO26's global
attention (C2PSA) / SPPF at P5 see a different context. It is pure inference-time preprocessing of the same 512 crop
(no extra information), so it is a legitimate part of the predictor.

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| e012-pad64-tta8 (run_predictor) | `configs/e012_pad64_tta8.json` through harness/run_predictor.py + score.py | **0.866 / 0.764 / 0.8115 / 0.7425**; 3-7 0.688, 8-12 0.778, 13+ 0.915; Chamfer 2.56 | **new best**, best.json updated. 478 crops in 241 s (~2 crops/s, GPU shared with two trainings) |
| e012-pad64-tta8 kp/merge | keypoint fusion median vs mean, merge 6 vs 7 (fast evaluator) | 0.811-0.812 | flat; keep mean, merge 6 |
| e012 pad64+pad128 (x4 each) / pad32+64+128 (x4 each) | multi-border TTA (`fuse_multi.py`) | 0.808 / 0.807 | no gain over one border; x8 dihedral at pad 64 is better |
| ens e012+e009, pad 64, x4 each | `fuse_multi.py` | 0.867 / 0.758 / 0.809 / 0.736 | below e012 pad64 x8 alone |
| e012-pad64-reflect | single view, border filled by reflecting the crop instead of grey | 0.847 / 0.693 / 0.763 / 0.692 | much worse (mirrored arms in the border): the gain needs a neutral grey surround |

Failure cases (`code/overlay.py` on the best predictions, worst 3-7-arm crops, `analysis/ov_pad64_tta8/`): the F1 = 0 crops are
starseg frames where the annotated animal is only partly in view at the frame edge while another star is fully visible; the
model traces the visible star. This is an ambiguity of which star is "central", not a localisation error.

Schedule change: e013 (yolo26m, queued after e011) shortened from 40 to 30 epochs (`overrides/e010.json`,
`configs/override_e010_to_e013.json`) so that it finishes inside the last round (~3 h after e011 ends).
Watchers: `yp_post_r6` (`code/post_r6.sh`) scores e011 and e013 with pad 64 (single / x4 / x8, `logs/sw_e011_pad64.log`,
`logs/sw_e013_pad64.log`) and fuses each with e012 pad 64 (`logs/fuse_e012_e011_pad64.log`, `logs/fuse_e012_e013_pad64.log`);
`yp_rot11` then tries rotation TTA on e011 (trained on rotated copies) on top of its pad-64 dihedral views (`logs/sw_e011_rot.log`).

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| e011 | e012 continued 25 epochs on the x4 rotated-copy set (sigma 0.2, pose 24, close_mosaic 5; 2.7 h, ~10 min/epoch at the end); single view, plain crop | 0.848 / 0.736 / 0.788 / 0.715; Chamfer 2.64 | +0.002 over e012 single view |
| e011-tta4 (queue_r4) | 4 flips, plain crop, conf grid 0.06-0.2 (too low) | 0.809 / 0.785 / 0.797 / 0.731 | superseded by the padded sweeps (tta4w rerun still in yp_post_r5) |
| e011-pad64 | single / x4 / x8 (sweep) | 0.798 / 0.807 / 0.813 | the border adds +0.011 single view, as for e012 |
| **e011-pad64-tta8** | pad 64, 8 dihedral views, merge 6, conf 0.35, dedup 7; **run_predictor + score.py** | **0.863 / 0.769 / 0.8129 / 0.7436**; 3-7 0.693, 8-12 0.780, 13+ 0.913; Chamfer 2.56 | **new best** (ties e012-pad64-tta8 0.8115; higher F1 and gmF1). `configs/e011_pad64_tta8.json`; 227 s for 478 crops |
| ens e012+e011 pad 64 | x4 each / x8 each (fuse_multi) | 0.810 / 0.813 (gmF1 0.746) | no gain at 2x cost |

End of this round (00:40 PST): best **e011-pad64-tta8, F1 0.8129, gmF1 0.744** (run_predictor), above our pipeline's F1 0.801
(gmF1 0.751 still above it; 3-7 arms 0.693 vs 0.692, 8-12 0.780 vs 0.762, 13+ 0.913 vs 0.908; Chamfer 2.56 vs 2.73 px).
The round's gain (+0.015) came from inference preprocessing (grey border), not training.
Still running on pose-a:
- `yp_q_r4`: **e013** (yolo26m from e002, e012 recipe, now 30 epochs at batch 8; log `logs/e010.log`, weights `runs/e013/`),
  started 00:20 PST at ~5-6 min/epoch -> ends ~03:00-03:30 PST. Its plain sweeps run in `yp_post_r5` (`logs/sw_e013_*.log`).
- `yp_post_r6`: after `logs/sw_e013_tta4w.log` -> e013 pad 64 single/x4/x8 (`logs/sw_e013_pad64.log`, cfg `runs/e013/cfg_pad64_tta8.json`)
  and the e012+e013 fusion (`logs/fuse_e012_e013_pad64.log`).
- `yp_rot11`: rotation TTA on e011 (trained on rotated copies) on top of its pad-64 dihedral views (`logs/sw_e011_rot.log`, sets
  4/8/f4r4/16; cfg `runs/e011/cfg_rot_pad64.json`; the predictor applies `pad` only to the 512 views).
- `yp_post_r5`: e011 tta4w (plain crop, wide conf grid) then waits for e013.
To collect: `grep OFFICIAL logs/sw_e013_pad64.log logs/sw_e011_rot.log; tail -3 logs/fuse_e012_e013_pad64.log`; confirm a winner
with run_predictor (`runs/<exp>/cfg_*.json`), copy cfg + metrics into configs/, update best.json.
Next ideas (last round): freeze e011-pad64-tta8 unless e013 or rotation TTA beats it by more than noise (~0.003); a cheaper
x4 config (0.807) for the timing table; time it with `run_predictor --bench`.

## Round 7 of the campaign (orchestrator round 6, the last; 2026-11-19 00:37 PST -)

Start: e013 (yolo26m) at epoch 2/30 but at ~8.8 min/epoch under contention (two keypoint_rcnn trainings + my rotation sweep),
so 30 epochs would end ~05:00 PST, after the round. I stopped it once its epoch-2 checkpoint was written (killed `yp_q_r4`,
`yp_post_r5`, `yp_post_r6`; their remaining steps only concerned e013) and continued it as **e014**: e013 last.pt (epoch 2)
trained 12 more epochs on the same recipe (sigma 0.2, pose 24, AdamW 1e-3, warmup 0.5, batch 8), close_mosaic 4
(`code/queue_r7.sh`, tmux `yp_q_r7`, log `logs/e014.log`), then pad-64 single/x4/x8 sweep (`logs/sw_e014_pad64.log`) and the
e011+e014 fusion (`logs/fuse_e011_e014_pad64.log`). 14 m-epochs in total vs e012's 50 s-epochs: a capacity check, not a full schedule.

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| e011-rot-pad64 | rotation TTA (45 + k*90 deg, 768 canvas) on top of e011's pad-64 dihedral views (`yp_rot11`, sweep_rot.py) | best 16 views 0.857 / 0.769 / 0.810 / 0.738; f4r4 0.810; dihedral x8 in the same sweep 0.8131 (official) | rotation TTA does not help even on the model trained on rotated copies. Dropped |
| e011-agree-rescore | rescoring fused clusters by cross-view geometric spread (exp(-spread/tau)) or support fraction (`code/agree_probe.py`) | all <= base 0.8132 | no signal: near-GT and other candidates at score 0.1-0.6 have the same median support (1.0) and spread (1.9 px) |
| relconf probe | per-crop relative score s / mean(top-k fused scores)^b, k 1/3/6, b 0.25-1 (`code/relconf_probe.py`), on e011 and e012 pad-64 x8 | F1 flat on both (0.806-0.814 vs 0.8132; 0.808-0.812 vs 0.8119), **gmF1 up in 17 of 18 settings** (+0.003 to +0.010) | hypothesis: on hard crops (blurry starseg) every score is low, so a global threshold drops their real arms; the per-crop ratio adapts it. k 3, b 0.25 chosen (max F1 on e011) |
| **e011-pad64-tta8-rel** | e011-pad64-tta8 + relative score (rel_k 3, rel_b 0.25), conf 0.35, dedup 7; **run_predictor + score.py** | **0.856 / 0.775 / 0.8135 / 0.7512**; 3-7 0.691, 8-12 0.783, 13+ 0.913; Chamfer 2.57 | **new best**: F1 ties 0.8129, gmF1 0.744 -> 0.751 (ours 0.751). `configs/e011_pad64_tta8_rel.json`, best.json updated |

New code: `postproc.rel_scores` + `postprocess(..., rel_k, rel_b)` (off by default), predictor config keys `rel_k`, `rel_b`.
| e014-pad64 | yolo26m (e013 epoch 2 + 12 epochs, e012 recipe), pad 64: single view / x4 | 0.837 / 0.746 / 0.789 / 0.714 ; x4 0.800 | below e011 (0.798 / 0.807); pose mAP50 at the end 0.891 vs e011 0.895 |
| e014-pad64-tta8 | x8, merge 6, conf 0.35, dedup 7 (official rescore) | 0.870 / 0.748 / 0.804 / 0.721; Chamfer 2.59 | m with 14 epochs does not beat s with 75 epochs on this recipe; a full m schedule (~4.5 h on the shared pod) did not fit the round |
| relconf on e014 | same probe, third model | F1 flat (0.799-0.806 vs 0.8046), gmF1 +0.006 to +0.022 in all 9 settings | the rel-score effect on gmF1 holds on all three models; k 3 / b 0.25 kept |
| ens e011+e014 pad 64 | x4 each / x8 each (fuse_multi) | 0.812 / 0.884 / 0.756 / **0.8149** / 0.739 | +0.002 F1 at 2x+ cost and lower gmF1: not adopted |

Timing (rough, contended: GPU shared with two keypoint_rcnn trainings and e014): `run_predictor --bench` of the best config,
96 crops: 1.8 crops/s at batch 1 (p50 510 ms), 2.2 crops/s at batch 8 (`runs/e011/timing_rel_contended.json`). 8 views x 800 px
of a small model; x4 views (F1 0.807) would roughly double it, single view pad 64 (F1 0.798) is ~8x faster.

**Final (frozen) config: e011-pad64-tta8-rel, val P 0.856 / R 0.775 / F1 0.8135 / gmF1 0.7512**, 3-7 0.691, 8-12 0.783,
13+ 0.913, Chamfer 2.57 px (ours: 0.820 / 0.784 / 0.801 / 0.751; 0.692 / 0.762 / 0.908; 2.73 px).
`configs/e011_pad64_tta8_rel.json` with `code/predictor.py` (checkpoint `pose-a:/workspace/pb/methods/yolo_pose/runs/e011/weights/best.pt`).
Training GPU time over the campaign: 26.3 h of training wall time on the shared A5000 (results.csv times, incl. aborted runs)
plus ~3-4 h of inference sweeps. Nothing of mine is running on pose-a at the end of this round (tmux sessions all finished).
What did and did not matter, in order of effect: TTA over dihedral views (+0.015-0.02), a 64-px grey border at inference
(+0.011-0.014), lenient OKS sigma 0.2 (+0.008 single view), longer training (+0.003-0.009); no effect: NMS vs NMS-free,
NMS IoU, smoothing, scale/rotation TTA, ensembles, distal boxes (worse), yolo26m at the schedules that fit, cross-view
agreement rescoring. Per-crop relative scores raise group-macro F1 only.

## Freeze (2026-11-19, 02:50-03:15 PST)

No experiment of mine was running on pose-a at the start (tmux sessions `e15`, `r8b` belong to keypoint_rcnn), so nothing
had to be stopped. Frozen package in `final/` (same on the pod, `/workspace/pb/methods/yolo_pose/final/`):
`predictor.py` (self-contained trim of code/predictor.py + postproc.py; all 8 views of all images go through the network
in chunks of 32 instead of one predict call per view), `config.json`, `setup_env.sh` + `requirements.lock.txt`
(exact pip freeze; tested on pose-a into a scratch venv, `final/setup_env_test.log`), `README.md`, `weights/best.pt`
(= runs/e011/weights/best.pt, sha256 ae057efb...c2b345, 22.9 MB).

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| final (e011-pad64-tta8-rel) | final/predictor.py + final/config.json through run_predictor + score.py | 0.8557 / 0.7746 / **0.8132** / 0.7503; 3-7 0.690, 8-12 0.783, 13+ 0.913; Chamfer 2.57 | reproduces best.json 0.8135 within 0.0003 (fp16 numerics of batching the views: median keypoint shift 0.03 px, arm count differs in 8/478 crops) |

Preliminary timing (`final/prelim_timing.json`, all 478 val crops, GPU shared with a keypoint_rcnn training at 80-100 %
util): batch 1 2.53 crops/s (p50 319 ms, p90 672 ms), batch 8 2.99, batch 32 2.77; my process <= 2.4 GB GPU memory.

## Final readout (2026-11-19, 13:05-13:20 UTC)

Single-pass variant `final/config_single.json`: the frozen predictor and checkpoint with ONE view (tta 1: no dihedral
TTA, no ensemble, no multi-scale); 64-px grey border, NMS head, rel_k 3 / rel_b 0.25 and dedup 7 kept. Only `conf` re-picked
on val (grid 0.20-0.55, `scratch/single_sweep/`, scored with the venv python because the pod's system python3 has no scipy):

| conf | P | R | F1 | gmF1 |
|---|---|---|---|---|
| 0.30 | 0.803 | 0.779 | 0.7906 | 0.7309 |
| 0.35 | 0.824 | 0.767 | 0.7941 | 0.7323 |
| **0.40** | **0.844** | **0.757** | **0.7979** | **0.7325** |
| 0.45 | 0.859 | 0.744 | 0.7975 | 0.7273 |
| 0.50 | 0.876 | 0.731 | 0.7970 | 0.7245 |

Chosen conf 0.40: val 0.8441 / 0.7565 / 0.7979 / 0.7325; 3-7 0.657, 8-12 0.772, 13+ 0.902; Chamfer 2.63 px
(`final/val_preds_single.json`, `final/val_metrics_single.json`). Note: with one view the predictor's raw network threshold
equals `conf`, so the relative score can only raise candidates that already pass it (frozen code, unchanged).
Test predictions (label-free `test_public`, 553 crops, not scored): `final/test_preds.json` (frozen config.json, 148.9 s)
and `final/test_preds_single.json` (config_single.json, 9.5 s), both via run_predictor --batch 8 on pose-a.

## Base version (2026-11-19, ~16:30-17:10 UTC)

The paper reports base performance only: one trained model's own weights, one pass per crop (no TTA views, ensembles,
soups or multi-scale). The single-pass readout above kept the frozen e011 checkpoint; here every trained single model with
cached pad-64 identity-view candidates was swept (`code/base_sweep.py`, emulating final/predictor.py with tta 1; conf
0.20-0.65, dedup 5-10, rel_b 0/0.25/0.5; log `scratch/base_sweep/base_sweep.log`):

| model | best single-pass val (fast evaluator) P / R / F1 / gmF1 | conf / dedup |
|---|---|---|
| **e012** (yolo26s, sigma 0.2, pose 24) | 0.855 / 0.751 / **0.7996** / 0.732 | 0.40 / 7 |
| e011 (e012 + rotated copies; frozen) | 0.844 / 0.757 / 0.7983 / 0.734 | 0.40 / 7 |
| e014 (yolo26m) | 0.837 / 0.746 / 0.7887 / 0.714 | 0.35 / 8 |
| e009 | 0.879 / 0.707 / 0.7836 / 0.699 (grid floor; 0.7925 at 0.15 in round 6) | 0.20 / 7 |

e001, e002 and e006-e008 were <= 0.778 single view unpadded (border adds ~0.014), so below e012. rel_b has no effect with
one view (raw network threshold = conf, rel only raises scores), so rel_b = 0. Base version = e012 checkpoint
(`final/weights_base/e012_best.pt`, sha256 13d551e8...b701e8, = runs/e012/weights/best.pt), `final/config_base.json`
(pad 64, tta 1, NMS iou 0.7, conf 0.40, dedup 7, fp16), frozen `final/predictor.py` unchanged.

| exp | what | val P / R / F1 / gmF1 | decision |
|---|---|---|---|
| base-e012-pad64 | final/predictor.py + config_base.json via run_predictor --batch 8 + score.py (venv python) | 0.8546 / 0.7507 / **0.7993** / 0.7319; 3-7 0.672, 8-12 0.768, 13+ 0.903; Chamfer 2.64 | **base version** (+0.0014 over e011 single pass 0.7979) |

Test predictions without labels: `final/test_preds_base.json` (553 crops, 8.7 s predict), not scored.
