# armseg ledger: arm instance segmentation (Ultralytics YOLO26-seg) + mask centreline

Pod pose-c (A40, shared with dlc; our cap 22 GB). Env: `/workspace/pb/methods/armseg/venv`
(python 3.11, torch 2.8.0+cu128, torchvision 0.23.0, ultralytics 8.4.215, scikit-image 0.25.2,
opencv-python-headless 4.12.0.88, shapely 2.1.2, scipy). Pod system python3 has no scipy, so the scorer
is run with the venv python (same harness/score.py code).

Code (`code/`, source of truth, rsynced to the pod):
- `convert.py`: arms_raw -> YOLO-seg polygons. Each arm is a tapered band around its polyline,
  half-width `hw(s) = clip(k * median arm length of the crop, hw_min, hw_max) * (1 - (1 - taper) s / L)`.
  Pixels claimed by several bands go to the arm with the smallest distance / local half-width,
  which clips the bands where arms meet at the disc. Neighbouring stars stay in the image unlabelled
  (they are negatives, which is what the scorer wants).
- `train.py`: YOLO26-seg training wrapper (flipud 0.5, fliplr 0.5, defaults otherwise; mosaic on).
  `ARMSEG_MEMFRAC` caps per-process GPU memory.
- `predictor.py`: harness Predictor. Round 2 added `mask_thr`/`box_pad` (patched retina-mask decoder; defaults = stock)
  and `finalize()`: optional centreline NMS (`cl_nms`) and a far-base filter (`far_ratio`, `far_abs`). YOLO predict (retina masks, fp16) -> conf filter -> greedy mask NMS
  (IoU or IoM) -> per mask: largest component, skeletonize, longest geodesic path (Dijkstra twice),
  optional end extension by the distance transform, Gaussian smoothing, resample 2 px, orient base->tip
  toward the centroid of all arm centrelines.
- `sweep.py`: one inference pass on val at low conf, then a grid over post-processing; scores each.
- `resume.py`: resume a run from last.pt with a new total epoch count (edits train_args.epochs; the linear lr
  schedule continues from the current epoch) and fewer dataloader workers.
- `err_breakdown.py` (FN/FP categories), `viz_nearmiss.py` (render worst crops), `best_config.json` (harness config).
- `oracle.py`: encoding upper bound (val label bands -> centreline -> score). `inspect_errors.py`, `table.py`.

Datasets on pod (`datasets/`): `rel09_t04` (k 0.09, taper 0.4, base half-width median 9.6 px),
`rel13_t05` (k 0.13, taper 0.5, hw_max 30, base half-width median 13.9 px).

## Round 1 (2026-11-17, 22:52 to ~02:20 PST)

| exp | what | val P / R / F1 / gF1 | decision |
|---|---|---|---|
| e000_dbg | n@512 epoch-4 snapshot, pipeline check | 0.784 / 0.357 / 0.491 / 0.290 | pipeline works |
| e001 | yolo26n-seg @512, rel09_t04, bs 32, stopped at epoch 12/20 (last.pt) | 0.812 / 0.605 / 0.693 / 0.596 | baseline; 3-7 arms F1 0.50 |
| e002 (1st try) | s@1024 bs16: 23 GB alone, over our cap, and 6 min/epoch | killed in epoch 1 | use 768 |
| e001_tta2 | e001 + 4-way flip TTA, masks pooled + mask NMS | 0.767 / 0.637 / 0.696 / 0.609 | +0.003 at 4x cost; not adopted |
| e002_ep8 / ep12 | yolo26s-seg @768, rel09_t04, bs 10, 50 ep; snapshots | ep8 0.607, ep12 0.648 (P 0.737 R 0.578) | stopped at ep12 (losing to e003) to free GPU for e004 |
| e003_ep8 / ep12 | yolo26s-seg @768, rel13_t05 (wider bands), bs 10, 50 ep | ep8 0.635, ep12 0.655 | |
| **e003_ep19** | same run, epoch 19/50 snapshot (`runs/e003/weights/snap_ep19.pt`) | **0.773 / 0.644 / 0.703 / 0.607**, ch 3.11 | best so far; run continues (tmux e003) |
| e004_ep8 | as e003 but mosaic=0 (keep the annotated star central so the model can use position), epoch 8/50 | 0.779 / 0.572 / 0.660 / 0.555 | at conf 0.2 0.654 vs e003_ep8 0.635: mosaic off helps early; run continues (tmux e004, started 00:54) |

Mid-training snapshots are confounded by the lr schedule (e001 at 12/20 has lower lr than e00x at 12/50);
the comparisons that matter are at equal epoch within the 50-epoch runs, and the final best.pt/last.pt.

Findings:
- Encoding upper bound (oracle, val label bands -> centreline): F1 0.987 (rel09) / 0.984 (rel13),
  median Chamfer 0.78 / 1.19 px. All loss is model error, not the mask->centreline step.
- Post-processing on e001 (24 configs): greedy mask NMS at IoU 0.3 beats 0.5 and 0.8 (+0.01-0.04 F1);
  IoM NMS equal to IoU NMS; extending skeleton ends by the distance transform is neutral (F1 -0.0002,
  Chamfer +0.08 px), so default extend=0. conf 0.2-0.25 best.
- Failures on 3-7-arm crops: tiny, low-contrast stars (lab IR footage), crops where a large neighbouring
  star is more salient than the annotated small one (model predicts the neighbour's arms), non-Pycnopodia
  six-armed stars.
- Speed: harness run_predictor 11.6 crops/s on the A40 at batch 8 (YOLO n ~21 ms/crop; the rest is CPU
  skeletonization, ~65 ms/crop). To optimise before the freeze.
- Throughput on the shared A40 (dlc running 1-2 jobs): s@768 bs10 takes 5.5-9 min/epoch with two of our
  runs in parallel (~17-19 GB together), so a 50-epoch run is ~6 h and spans rounds.

## Next round (2)
- Collect e003 and e004 when finished (`code/collect.sh e003 best.pt 768`, also last.pt); log, update best.
- If mosaic=0 helps, keep it. Then: wider bands still (k 0.17), yolo26m-seg / l-seg, imgsz 1024 for small stars,
  agreement-boosted TTA (score = mean conf over flips that agree) instead of NMS pooling.
- Faster post-processing before the freeze (GPU->CPU sync dominates on the shared GPU).

End of round 1 (02:00): e003 at epoch ~20/50 and e004 at ~8/50 still training in tmux on pose-c
(logs `logs/e003.log`, `logs/e004.log`). GPU time used so far ~6.3 h of shared-A40 wall time.

## Round 2 (2026-11-18, 01:53 to ~05:20 PST)

Pod facts learned: pose-c's container has a CPU quota of **7.65 cores** (cgroup cpu.max 765000/100000; `nproc` says 96)
and a 50 GB memory limit. Training is CPU-bound (dataloader augmentation), so throughput collapses when dlc runs
several jobs: e003 went from 1.2 it/s to 3.7-6.4 s/it at ~02:20 PST when dlc started a third training and an evaluation
sweep. Use `--procs 4` for sweeps, `workers=4` for training, no CPU-device inference, no `cache=ram` (memory limit).

Error anatomy of e003_ep19 (conf 0.15; `err_breakdown.py`): of 1708 FN, 922 have no prediction within 16 px (missed
arms), 456 have an unmatched prediction at 8-16 px (localisation), 330 sit next to a prediction already matched to
another arm (merged / between-arm masks). Of 909 FP: 369 far from any GT (neighbours, spurious), 415 near-misses,
125 duplicates. Near-miss predictions are as often too short as too long (pred/GT length ratio quartiles 0.81 / 1.24).
Fixing every near-miss would reach F1 ~0.80, so both detection and mask quality limit us; the model, not the
post-processing, is the bottleneck.

| exp | what | val P / R / F1 / gF1 | decision |
|---|---|---|---|
| e004 | stopped at epoch 9/50 (snap_ep8 scored in round 1; last.pt kept as snap_ep9_last.pt) | - | killed to free GPU for e005; mosaic=0 carried into e005 |
| e003_ep19_mthr | mask probability threshold 0.4 / 0.3 | F1 0.7024 / 0.7002 (vs 0.7027) | keep 0.5 |
| e003_ep19_boxpad | crop masks to box + 6 px | F1 0.6919, Chamfer +0.36 | rejected |
| **e003_ep19_post2** | + far-base filter (far_ratio 3, far_abs 10); centreline NMS 3-5 px neutral; conf 0.1 worse | **0.784 / 0.640 / 0.705 / 0.606** | new best (+0.002), adopted |
| e003_ep19_isz896 | test-time imgsz 896 | F1 0.697 | rejected (1024/640 aborted: GPU cap) |
| e005 | yolo26m-seg @768, rel13_t05, bs 8, **mosaic 0 + degrees 180** (rotation aug; stars are rotation-symmetric), started 02:00 with 40 epochs, resumed at epoch 3 with 30 epochs, workers 4 | running | collect next round |
| e003 (cont.) | resumed after epoch 25 with total epochs 36 instead of 50 (time budget), workers 4; close_mosaic=10 now applies from epoch 27 | running | collect next round |

Early e005 val mask mAP50 (ultralytics): epochs 1-3 0.32 / 0.33 / 0.34 vs e004 0.37 / 0.29 / 0.39: rotation makes the
task harder early on; judge it at the end.

Round 2 throughput note: at 03:10 PST both runs were resumed once more with workers=8 (workers=4 starved them: CFS shares
the 7.65-core quota per runnable thread and dlc had ~60 python processes, incl. a 40-worker evaluation). Even so, at
03:28 PST e003 ran 5.2 s/it (~35 min/epoch, 10 epochs left = ~6 h) and e005 4.1 s/it (~35 min/epoch, 26 left),
GPU utilisation 13-50 %. If contention stays this high, shorten e005 again (resume.py --epochs) or stop it in favour of
e003, and run future experiments at imgsz 512 (2.25x less augmentation CPU per image; e001 n@512 was already 0.693).

GPU wall time (shared A40) so far: round 1 ~6.3 h, round 2 ~7 h (e003 3.5 h, e005 3.3 h, sweeps 0.3 h) = ~13.5 h.

## Next round (3)
- Collect e003 (36 epochs; `code/collect.sh e003 last.pt 768`, then rerun the best post with far_ratio 3) and e005 when
  finished, or score snapshots (copy last.pt to snap_epN.pt; snap_epN = N epochs completed). Use `--procs 4`.
  collect.sh grid does not yet include far_ratio: add `--base '{"extend":0,"far_ratio":3}'`.
- Compare e005 (m, rotation, mosaic 0) with e003 (s, mosaic) at final: decides model size / rotation for the next run.
- Candidates: s or m @512 with mosaic 0 (cheap on CPU), yolo26l-seg if m >> s, longer schedule on the winner.

End of round 2 (03:37 PST): tmux `e003` (resume2, epoch 26/36 at 44 %, ~4.6 s/it, log `logs/e003_resume2.log`) and
`e005` (resume2, epoch 4/30 at 39 %, ~4.4 s/it, log `logs/e005_resume2.log`) are running on pose-c, 20.5 GB together.
`runs/e003/weights/snap_ep24.pt` (= last_before_resume_24.pt, 24 epochs done) has not been scored. Best stays
e003_ep19_post2 (F1 0.705).

## Round 3 (2026-11-18, 03:36 to ~07:00 PST; pod clock is UTC)

Start: e003 at epoch 26/36, e005 (m@768, mosaic 0, degrees 180) at epoch 4/30 at ~35 min/epoch (15 h to go). **Stopped e005**
(03:38 PST; `runs/e005/weights/last.pt` = 3 epochs, resumable with resume.py) because it could not finish within the campaign,
it pushed us to our 22 GB cap so nothing could be scored, and it slowed e003. Started **e006** in its slot: yolo26l-seg
@512 (2.25x less dataloader CPU per image than 768; GPU has headroom since training is CPU-bound), rel13_t05, mosaic 0,
bs 16, 30 epochs, workers 8 (log `logs/e006.log`). dlc's 40-worker evaluation ended ~04:00 PST and both runs sped up
(e003 35 -> 9.5 min/epoch, e006 13 -> ~6 min/epoch).

| exp | what | val P / R / F1 / gF1 | decision |
|---|---|---|---|
| e003_ep24 | snap_ep24 (mosaic still on), post2 config (conf 0.15, mask NMS 0.3, far 3) | 0.815 / 0.658 / 0.728 / 0.634 | +0.023 over ep19: training length matters most |
| e003_ep24_iou0.9 | box NMS IoU 0.9 instead of ultralytics' 0.7 | 0.812 / 0.670 / 0.734 / 0.639 | hypothesis (axis-aligned boxes of neighbouring arms overlap > 0.7, so box NMS deletes real arms) holds: +0.006, R +0.012. Adopted |
| e003_ep24_iou0.99 | box NMS IoU 0.99, max_det 100 | 0.830 / 0.646 / 0.726 | max_det 100 fills with duplicates; R falls |
| e003_ep24_iou0.9_md300 | iou 0.9 / 0.95 x max_det 300 x conf 0.1-0.175 x mask NMS 0.25/0.3 | best 0.795 / 0.684 / 0.735 / 0.645 (conf 0.125) | flat plateau 0.730-0.735; adopt iou 0.9, max_det 300 |
| e003_ep24_split | split centrelines at the point nearest the animal centre (U-shaped tip-disc-tip lines from merged masks), ratio 0.3/0.5/0.7 | F1 0.725 / 0.719 / 0.710 | recall unchanged: merged U-lines are rare. Rejected (`split` option kept, default 0) |
| **e003 final (36 ep)** | `runs/e003/weights/final_ep36.pt` (= last.pt after 36 epochs; last 10 epochs mosaic off), iou 0.9, max_det 300, far 3; conf {0.1,...,0.2} x mask NMS {0.25,0.3} | **0.837 / 0.720 / 0.774 / 0.694** (conf 0.2, NMS 0.3) | new best; recall +0.06 from the annealed end of training. conf 0.125 gives the best gF1 (0.707, F1 0.771) |

Failure viz (`viz/r3_a.jpg`, e003_ep19): most crops with many missed arms are lab IR footage where the star is a
low-contrast blob and the annotator inferred curled arms that are barely visible (0 predictions on some); others are
near-misses where parallel arms crowd on one side.

Ultralytics val mask mAP50 by epoch (equal-epoch comparison): e006 (l@512, mosaic 0, 30-ep schedule) 0.385 0.396 0.378
0.426 0.476 0.490 ... 0.544 (ep10) vs e003 (s@768, mosaic) 0.325 ... 0.514 (ep10) and e004 (s@768 mosaic 0) 0.365 ... 0.509 (ep9).
e003 mAP50 at 36 epochs: 0.657.

New code: `post_from_preds.py` (rerun finalize variants on a saved prediction file), `curve.py` (val mAP by epoch),
`addres.py` (append results.jsonl locally), `predictor.split_through_centre`.
| e003_final36 (harness) | same weights and config through `harness/run_predictor.py` + `code/best_config.json` (conf 0.2, mask NMS 0.3, iou 0.9, max_det 300, far 3) | **0.837 / 0.720 / 0.774 / 0.694**, 3-7 0.591, 8-12 0.738, 13+ 0.904, Chamfer 2.90 | **best** (best.json); 478 crops in 40 s (~12 crops/s, shared A40) |
| e003_final36 grids | conf 0.25/0.3 (0.771/0.764); mask NMS 0.4 (-0.003); box iou 0.7 control 0.772; far_ratio {0,2,3,4} x cl_nms {0,4}: 0.7732-0.7740 | - | post-processing is flat; the model is the lever |

Error anatomy of e003_final36 (`err_breakdown.py`): FN 1344 = 669 arms with no prediction within 16 px (was 922 at ep19),
380 near misses (8-16 px), 295 next to a prediction already matched to another arm; FP 674 = 341 near misses, 170
duplicates, 163 far. Missed arms are short (median GT length of FN 79 px vs 110 px for TP).

Running at the end of round 3 (06:00 PST), both in tmux on pose-c:
- **e006**: yolo26l-seg @512, rel13_t05, mosaic 0, bs 16, 30 epochs (from COCO weights), epoch 17/30, ~6-8 min/epoch,
  10.4 GB, log `logs/e006.log`. Val mask mAP50 0.603 at epoch 16 (e003 at 16: ~0.55; e003 final 0.657).
- **e007**: fine-tune of e003 final (`runs/e003/weights/final_ep36.pt`) for 16 more epochs, s@768, mosaic 0,
  AdamW lr0 5e-4 -> lrf 0.05 (linear), no warmup, bs 10, 8.2 GB, log `logs/e007.log`, epoch 3/16 at ~10 min/epoch.
  Hypothesis: e003's mAP was still rising at epoch 36 (0.641 at 28 -> 0.657 at 36) and the lr had decayed to 2e-5, so more
  annealed epochs without mosaic should add recall. mAP50 0.640 / 0.638 at epochs 1-2 (lr bump), judge at the end.
- e005 (m@768, rotation 180, mosaic 0) is stopped at 3 epochs; not worth resuming unless e006 shows that size helps a lot.

GPU wall time (shared A40): rounds 1-2 ~13.5 h; round 3 ~5.5 h (e003 2.3 h, e006 2.3 h, e007 0.4 h, sweeps 0.5 h) = ~19 h.

## Next round (4)
- Collect e006 (`venv/bin/python code/sweep.py --exp e006 --tag final30 --weights runs/e006/weights/last.pt --imgsz 512
  --procs 4 --iou 0.9 --raw '{"max_det":300}' --base '{"extend":0,"far_ratio":3}' --grid '{"conf":[0.15,0.2,0.25],"mask_nms":[0.3]}'`)
  and e007 (same with --imgsz 768, weights runs/e007/weights/last.pt). Copy last.pt to a named file first.
- If l@512 >= s@768 at equal epochs, the next run is l@512 (or l@640) with a longer schedule (50 ep) and/or fine-tuning
  as in e007; if e007 helps, apply the same fine-tune to the winner.
- Ideas for the missed short arms: higher mask resolution (mask_ratio 2), narrower bands near the tip (taper), imgsz 640-768 for l.
- Faster post-processing before the freeze (skeletonization ~65 ms/crop on CPU).

Late round 3: **e006_ep16** (l@512 snapshot after 16/30 epochs, same post as best) val P 0.816 / R 0.672 / F1 **0.737** / gF1 0.638
(13+ 0.881): above e003 snap_ep24 (0.735 with the same post) at an earlier, less-annealed point, so l@512 looks stronger than
s@768 per epoch and costs less CPU. e005 logged in results.jsonl as stopped (val null).

## Round 4 (2026-11-18, 06:01 to ~09:30 PST)

Start: e006 at epoch 17/30, e007 at 3/16, both training. Failure viz of e003_final36 (`viz/r4_a.jpg`, `viz/r4_b.jpg`): the
remaining misses are lab IR crops with edge-on or curled stars (arms inferred by the annotator, barely visible), small
stars in Wyze tank footage, and crowded arms on one side; few are fixable by post-processing.

New code: `ens_sweep.py` (members = (weights, imgsz, flip) with flips h/v/hv and transpose t*, run once at conf 0.05, then
fusion grid) and `Predictor` option `members` + `vote_fuse()` (same fusion inside the harness predictor; config
`code/cfg_e003_tta4.json`). Vote fusion: greedy clusters by mask IoU > mask_nms over the pooled masks of all members;
fused score = sum over members of that member's best score in the cluster / n_members (rewards agreement, like WBF);
fused mask = pixel majority of the members' best masks (fmask avg) or the leader mask (top).

| exp | what | val P / R / F1 / gF1 | decision |
|---|---|---|---|
| e003_tta2vote | e003 final + h-flip, vote fusion, conf 0.2 | 0.844 / 0.723 / 0.779 / 0.698 | pooled NMS ("cat", as in round 1) 0.777; vote +0.002 over cat |
| **e003_tta4vote** | 4 flips (none,h,v,hv), vote, fmask avg, conf 0.2 | **0.850 / 0.726 / 0.783 / 0.705** | +0.009 over single pass; harness run_predictor reproduces 0.7829 exactly (146 s / 478 crops on the shared A40 = 3.3 crops/s) |
| e003_tta8vote | 8-way dihedral (flips x transpose), vote, avg, cluster IoU 0.3, conf 0.2 | 0.857 / 0.724 / 0.785 / 0.703 | +0.002 over 4-way at 2x cost; cluster IoU 0.2/0.4 within 0.002 |
| e006_ep28 | l@512 snapshot after 28/30 epochs (copied last.pt), single pass, iou 0.9, max_det 300, far 3, conf 0.2 | 0.831 / 0.718 / 0.770 / 0.684 | about equal to e003 final (s@768); Chamfer 2.94 vs 2.90 px |
| ens e003+e006ep28 | two-model vote ensemble (no flips), fmask top, conf 0.2 | 0.840 / 0.722 / 0.777 / 0.694 | less than e003 flip TTA: the two models miss the same arms; coarse 512 masks hurt fmask avg |

**Incident (07:26 PST)**: the pod's 50 GB container memory limit was hit (memory.events oom_kill 2) while dlc ran ~8 training
processes, our two trainings (8 workers each) and my e006_ep28 sweep (Pool 4 holding all val masks). The kernel killed e006
(in epoch 29/30) and e007 (in epoch 13/16). Both resumed from last.pt at 07:45 PST with workers 6 (`logs/e006_resume.log`,
`logs/e007_resume.log`). Lesson: check `/sys/fs/cgroup/memory.current` (limit 50 GB) before a sweep; sweeps with --procs 2.

## Round 5 (orchestrator "round 2" rerun; 2026-11-18, 13:06 to ~16:30 PST)

The round-4 agent ended without closing its ledger; collected from the pod logs (`logs/r4_chain.log`): e007 final16 single
0.782, e007 TTA4 0.7863, e006 TTA4 0.7861 (logged in results.jsonl with round 4). e008 and e009 had finished unscored.
At 13:06 PST no job of ours ran and dlc was idle on the GPU, so training ran fast at first (l@512 ~1 min/epoch), until
dlc restarted ~4 trainings (~3.5-6 min/epoch after that).

| exp | what | val P / R / F1 / gF1 | decision |
|---|---|---|---|
| e008_final12 | fine-tune of e006 (l) at imgsz 768, 12 ep (round 4 run) | 0.850 / 0.718 / 0.778 / 0.685 | = e006 (0.777): 768 does not help l |
| e009_final10 | fine-tune of e007 (s) at imgsz 1024, 10 ep (round 4 run) | 0.834 / 0.727 / 0.777 / 0.697 | < e007 (0.782): 1024 does not help |
| ens_e006e007_tta4 | 8-member vote ensemble: e006 (l@512) + e007 (s@768), 4 flips each, fmask avg | 0.853 / 0.738 / 0.792 / 0.710 (conf 0.2); conf 0.175: 0.840 / 0.750 / **0.7922** / 0.714 | +0.006 over the best single-model TTA: two lineages err differently |
| ens_e006e007e008_tta4 | 12 members (+ e008) | F1 0.7915 | e008 adds nothing (same lineage as e006) |
| ens_..._shortconf | length-dependent conf (lines < 0.6 x median kept at conf_short 0.1/0.14) | F1 0.7865-0.7921 (all <= baseline) | rejected: recovered short arms come with as many FPs |
| **e010_final14** | **rotation fine-tune**: e006 final30 + 14 ep, l@512, degrees 180, mosaic 0, AdamW 5e-4 -> 0.05, no warmup, bs 16 | single 0.855 / 0.719 / 0.781 / 0.685; TTA4 0.863 / 0.727 / **0.7892** / 0.698 | rotation adds +0.003-0.004 over e006/e008 (single and TTA); mask mAP50 0.678 at ep13, highest of all runs (others 0.665-0.669) |
| ens_e007e010_tta4 | e007 (s@768) + e010 (l@512 rot), 4 flips each, conf 0.175 | 0.844 / 0.748 / **0.7927** / 0.711 | best so far (+0.0005 over e006+e007) |

Error analysis (e007 TTA4, `code/ana_len.py`, `code/ana_fn.py`, `code/ana_lowconf.py`): recall by GT arm length is 0.23 (<30 px),
0.51 (30-60), 0.72 (60-100), 0.83 (100-150), 0.85 (>150); the encoding oracle recovers >= 0.99 at every length, so short arms are
a model problem. Most missed short arms have no prediction near them (272 of 450 misses < 60 px); of the missed short arms,
88 have no raw mask covering them, 197 have one with score < 0.2, 145 one with score >= 0.2 that loses in fusion/matching.
Lowering conf for short lines did not help (above). Recall by crop median arm length: 0.14 (<50 px), 0.57 (50-80), 0.75 (80-120),
0.82 (120-180). By source: starseg F1 0.752, starseg_lab 0.749, arm_pit 0.917, sleepy_stars 0.823. Failure views
`viz/r5_a.jpg`, `viz/r5_b.jpg`: lab IR crops with inferred, barely visible arms; a broad-armed non-Pycnopodia star gets doubled lines.

Code: `ens_sweep.py` now caches raw member outputs (`runs/ens/cache/*.pkl`, keyed by weights/imgsz/flip/conf/iou/max_det), stores
the per-crop mask IoU sparsely (identical result, 0.7927 both ways), and has `--load-floor`; `predictor.short_conf_filter`
(conf_short/short_rel; default off); `cfg_ens67_tta4.json` (harness config of the 8-member ensemble).
Memory: a 12-member ensemble sweep held ~16 GB of packed masks per process while 3 trainings + dlc ran; anon reached 31 GB of the
50 GB limit, so I stopped it and reran with `--load-floor 0.08`.
| e010_tta8vote | e010 + 8-way dihedral TTA | F1 0.7902 (+0.001 over 4-way, 2x cost) | not adopted; e007x4 (weight 2) + e010x8: 0.7914 |
| ens_e006e007e010_tta4 | 12 members (e006 + e007 + e010), load floor 0.08 | F1 0.7913 | below e007+e010: e006 and e010 share a lineage; lineage diversity is what counts |
| ens_e007e010 grid | cluster IoU {0.25, 0.35} x weights {equal, e010 x1.5} | 0.7896-0.7923 | flat; keep IoU 0.3, equal weights |
| **ens_e007e010_tta4_harness** | `harness/run_predictor.py` + `code/cfg_ens7_10_tta4.json` | **0.844 / 0.747 / 0.7924 / 0.711**, 3-7 0.636, 8-12 0.753, 13+ 0.915, Chamfer 2.78 | **best** (best.json); 478 crops in 317 s on the contended A40 (~1.5 crops/s) |

Training launched this round (both in tmux on pose-c):
- **e012**: rotation fine-tune of e007 final16 (s@768), degrees 180, mosaic 0, AdamW 5e-4 -> 0.05, no warmup, bs 10, 12 epochs, workers 6,
  ~9 min/epoch under contention (log `logs/e012.log`). A queued tmux chain `r5e012` (`logs/r5_e012.sh`, output `logs/r5_e012.log`) waits for it,
  copies last.pt to `final12.pt`, and scores single pass, TTA4 and the e010 + e012 TTA4 ensemble.
- **e011**: third lineage from COCO: yolo26m-seg @640, rel13_t05, mosaic 0, degrees 180, bs 12, SGD (auto), started with 40 epochs, resumed
  after epoch 5 with 32 total (resume.py; time budget), workers 6, ~9-14 min/epoch under contention (logs `logs/e011.log`,
  `logs/e011_resume.log`). Mask mAP50 0.461 at epoch 6.
| e012_final12 | rotation fine-tune of e007 (s@768), 12 ep, degrees 180 (otherwise as e010) | single 0.841 / 0.731 / 0.782 / 0.693; TTA4 0.847 / 0.739 / 0.789 / 0.700 | single = e007; TTA4 +0.003 over e007 TTA4: rotation helps most under flip TTA |
| ens_e010e012_tta4 | the two rotation fine-tunes (two lineages), 4 flips each | F1 0.7921 (conf 0.25) | = e007+e010: two-lineage ensembles saturate at ~0.792 |
| ens_e006e007e010e012_tta4 | 16 members: both lineages x two snapshots x 4 flips, equal weights, load floor 0.1, conf 0.175 | 0.849 / 0.746 / **0.7940** / 0.707 | best val F1 (+0.0013 over the 8-member at 2x cost); harness config `code/cfg_ens4x4_tta4.json` (mconf 0.1 = load floor) |
| **ens_e006e007e010e012_tta4_harness** | `harness/run_predictor.py` + `code/cfg_ens4x4_tta4.json` | **0.849 / 0.746 / 0.7942 / 0.707**, 3-7 0.627, 8-12 0.757, 13+ 0.919, Chamfer 2.75 | **best** (best.json); 478 crops in 367 s on the contended A40 (~1.3 crops/s). Cheaper: 8-member e007+e010 0.7924 at ~1.5 crops/s |

Findings this round: (1) rotation augmentation (degrees 180) is the first training change since round 3 that helps: +0.003-0.004
F1 under TTA for both lineages, highest mask mAP (0.678). (2) Ensembles gain from lineage diversity, not from more snapshots of
one lineage: two lineages give 0.792-0.793, a second snapshot per lineage +0.0013. (3) Resolution (768/1024) and post-processing
(length-dependent conf, cluster IoU, member weights, dihedral TTA) are flat. (4) Short arms (< 60 px, 16 % of GT arms) are the
main recall loss (recall 0.46) and are a detection problem of the model.

GPU wall time (shared A40, rough): rounds 1-3 ~19 h; round 4 ~9 h (e006 end, e007, e008, e009, ensembles); round 5 ~5.5 h
(e010 0.9, e011 2.1 so far, e012 1.5, ensembles/harness 1.0) = **~34 h**.

Running at the end of round 5 (15:50 PST), in tmux on pose-c (our GPU use ~19 GB):
- **e011** (third lineage): yolo26m-seg @640 from COCO, degrees 180, mosaic 0, bs 12, 32 epochs (resumed once to shorten), epoch ~13/32 at
  ~5-9 min/epoch, mask mAP50 0.530 at epoch 12; logs `logs/e011_resume.log`. ETA ~2-3 h.
- **e013** (fourth lineage): yolo26l-seg @640 from COCO, degrees 180, mosaic 0, seed 1, bs 8, 30 epochs, workers 6, started 15:46 PST at
  ~7-9 min/epoch; log `logs/e013.log`. ETA ~4 h (next round or the one after).

## Next round (6)
- Collect e011 when done (`cp runs/e011/weights/last.pt runs/e011/weights/final32.pt`; single pass with `code/sweep.py --imgsz 640 --iou 0.9
  --raw '{"max_det":300}' --base '{"extend":0,"far_ratio":3}' --grid '{"conf":[0.15,0.2,0.25],"mask_nms":[0.3]}'`, then TTA4 with
  `code/ens_sweep.py` (caches member outputs in `runs/ens/cache`)). Ensemble it with the two existing lineages (e007/e012 s@768, e006/e010
  l@512): hypothesis: a third lineage adds more than the +0.0013 of a second snapshot. Use `--load-floor 0.1` for >= 12 members and
  check `/sys/fs/cgroup/memory.stat` anon (limit 50 GB) first.
- If e011's single pass is >= 0.775, consider a rotation fine-tune of it at lower lr (as e010/e012) before ensembling.
- Collect e013 when done (same recipe, imgsz 640).
- Short-arm recall is the remaining structural gap; ideas: training scale augmentation toward zoom-in (scale 0.5 -> larger range), or
  oversampling crops with short arms (train image weights). Speed: post-processing before the freeze.

## Round 6 (orchestrator "round 3"; 2026-11-18, 15:47 to ~19:15 PST)

Start: e011 (m@640, rotation, 32 ep) at epoch 15/32 and e013 (l@640, rotation, seed 1, 30 ep) at epoch 1/30, both training
(~19-20 GB of GPU together, so inference this round ran under `ARMSEG_MEMFRAC=0.05` = 2.2 GB, batch 4).

Diagnosis before guessing (`code/ana_nearmiss.py`, `code/ana_crops.py`, `viz/r6_a.jpg`, on the round-5 best ensemble): the 349
near misses (unmatched pairs at 8-16 px) are offset along their whole length (pred->GT and GT->pred mean distance both ~10 px;
length ratio 0.6-1.7), not just at an end, so end trimming or extension cannot fix them. The worst 3-7-arm crops are curled or
edge-on stars in lab IR footage (arms inferred by the annotator) and Wyze tank views; the model draws plausible but different
arms. Matched arms have a median base error of 9 px and tip error of 3.7 px. Val crops are size-normalised (star extent
220-350 px), so a zoom-in second pass is not worth building (only 7 crops have median arm length < 50 px).

| exp | what | val P / R / F1 / gF1 | decision |
|---|---|---|---|
| ens_e007e010_tta4_sc640 | round-5 8-member (e007 @768 + e010 @512, 4 flips) + both models @640 (none, h) = 12 members | 0.850 / 0.747 / **0.7951** / 0.712 | test-time scale diversity helps: +0.0027 over the same 8 members |
| ens4x4_tta4_sc640 | round-5 16-member + the four 640 views (20) | 0.855 / 0.744 / 0.7955 / 0.712 | +0.0013 over the 16-member |
| **X1_e007e010_2scale_tta4** | e007 @768 + @640, e010 @512 + @640, 4 flips each (16 members), conf 0.175 | 0.858 / 0.744 / **0.7971** / 0.713 | best; conf 0.15 0.7960, 0.2 0.7966 |
| X2 | e007 @768 x4, e010 @512 x4, 640 (none,h) both, e007 @896 (none,h), e010 @768 (none,h) | F1 0.7958 | upscaled views are worse than a full 640 set |
| X4 | as X1 with 576 instead of 640 | F1 0.7932 | 576 adds nothing; 640 is the useful second scale |
| X3 | X1 + 576 x4 for both (24 members, floor 0.15) | F1 0.7959 | no gain over X1 |
| X5 | e006, e007, e010, e012 each at native size and 640, 4 flips (32 members, floor 0.15) | F1 0.7967 | = X1 at 2x cost: more snapshots of the same two lineages saturate |
| **X1_harness** | `harness/run_predictor.py` + `code/cfg_X1.json` (mconf 0.12, `fuse_cpu`) | **0.858 / 0.744 / 0.7971 / 0.713**, 3-7 0.640, 8-12 0.759, 13+ 0.917, Chamfer 2.75 | **best** (best.json); reproduces the sweep exactly; 776 s / 478 crops (~0.6 crops/s) with host-side fusion under a 2.2 GB GPU cap |

Code this round: `ens_sweep.py` `--bs`, `--cache-only`, `ARMSEG_MEMFRAC`, frees per-member copies while building the fusion data
(peak host memory roughly halved); `guarded.sh` (kills a sweep if the pod cgroup's anon memory passes 43 GB, so the kernel OOM
killer never picks a training: my first 20-member sweep was OOM-killed at ~16:05 PST, oom_kill count 2 -> 3, trainings survived);
`predictor.vote_fuse` computes the pairwise mask IoU as an exact sparse product on the host (the dense float matrix needed
>1.3 GB of GPU) and `fuse_cpu` option (pool member masks on the host); `ARMSEG_MEMFRAC` also honoured by the Predictor
(development only); `mkcfg.py` (members json -> harness config); `convert.py --own-frac` (see e014).
| X1_clusteriou | X1 with cluster IoU 0.25 / 0.35 | F1 0.7948 / 0.7954 | keep 0.3 |
| X6 | X1 + e010 transposed views (t, th, tv, thv), 20 members | F1 0.7964 | dihedral views add nothing on top of scale views |
| X1_fmaskthr_smooth | fused-mask vote fraction {0.4, 0.5, 0.6} x smoothing sigma {2, 4} (`fmask_thr` option) | 0.7938-0.7976 | 0.5 / 0.6 and sigma 2 / 4 all within 0.0005: flat; keep 0.5 / 2 |
| e011_ep24_tta4 | e011 (m@640, rotation) snapshot after 24/32 epochs, 4 flips | 0.855 / 0.692 / 0.765 / 0.668 | well below e007 / e010 TTA4 (0.786 / 0.789) at this point |
| X1_plus_e011ep24 | X1 + e011 ep24 x4 flips (20, equal weights) | F1 0.7953 | a weaker lineage at equal weight dilutes the vote; judge the final e011 |
| e011_final32 | e011 final: yolo26m-seg @640 from COCO, rotation, mosaic 0, 32 ep; single pass | 0.850 / 0.714 / 0.776 / 0.684 | weaker than e007 (0.782) / e010 (0.781); mask mAP50 lagged e006 all along (0.640 vs 0.661 at epoch 26) |
| e011_2scale_tta4 | e011 @640 + @512, 4 flips each (8) | F1 0.7846 | |
| X1_plus_e011 | X1 + e011 @640 x4 (20) | F1 0.7966 (conf 0.2) | no gain: the third lineage is weaker and errs like the others |
| X1_plus_e011_2scale | X1 + e011 @640 and @512 x4 (24) | F1 0.7962 | no gain |

e014 (new lineage, started 19:00 PST): hypothesis from round 5's error analysis (short arms < 60 px have recall 0.46; with
hw = 0.13 x the crop's median arm length every short arm bud is a blob nearly as wide as long, hard to tell from the disc).
`convert.py --own-frac 0.2` caps each arm's base half-width at 0.2 x its own length (only arms shorter than ~70 px change), dataset
`datasets/rel13_t05_own20` (oracle F1 0.9836, = rel13_t05 0.984). Training: yolo26l-seg @512 from COCO, degrees 180, mosaic 0,
seed 2, bs 8, 30 epochs, workers 6, `ARMSEG_MEMFRAC=0.24` (log `logs/e014.log`; first launch at bs 12 took 15.8 GB, over our share
with e013, so it was restarted at bs 8 = 8.5 GB). Compare its short-arm recall (`code/ana_len.py`) with e006 (same recipe, no cap).

Findings this round: (1) test-time scale diversity is the one cheap gain left: each lineage at its training size and at 640
gives +0.003 over the round-5 ensembles (X1 0.7971 with 16 members from two models, vs 0.7942 from four models). (2) 576, 768/896
upscales, dihedral transposes, cluster IoU, fused-mask vote fraction and smoothing are all flat (+-0.0005). (3) A third lineage
from COCO (e011, m@640) is weaker (0.776 single) and does not help the ensemble; new lineages only help when they are as strong
as e007/e010, which needed ~45-50 epochs including a low-lr fine-tune. (4) Near misses are whole-arm offsets on ambiguous
(curled, edge-on, low-contrast) arms; post-processing cannot fix them.

GPU wall time (shared A40, rough): rounds 1-5 ~34 h; round 6 ~7.5 h (e011 3.0, e013 3.3, e014 0.3, caches/harness 0.9) = **~41.5 h**.

Running at the end of round 6 (19:05 PST), in tmux on pose-c (our GPU ~18.7 GB):
- **e013**: yolo26l-seg @640 from COCO, rotation, mosaic 0, seed 1, bs 8, 30 epochs, epoch ~14/30 at ~9-10 min/epoch (ETA ~21:40 PST),
  log `logs/e013.log`; mask mAP50 tracks e006 (0.544 vs 0.550 at epoch 12).
- **e014**: own-length band cap lineage (above), epoch 1/30 at ~8 min/epoch (ETA ~23:00 PST), log `logs/e014.log`.

## Next round (7)
- Collect e013 (`cp runs/e013/weights/last.pt runs/e013/weights/final30.pt`; caches with `code/ens_sweep.py --cache-only --bs 4`
  under `ARMSEG_MEMFRAC=0.05` at 640 and 512, 4 flips) and e014 (512 and 640). Score single pass, X1-style 2-scale TTA, and
  X1 + each (use `code/guarded.sh` around every fusion sweep; load floor 0.12 for <= 20 members, 0.15 above).
- If e013 or e014 single pass >= 0.775, give it the e010-style low-lr fine-tune (AdamW 5e-4 -> 0.05, no warmup, degrees 180,
  12-14 ep) before ensembling: e011 showed a from-COCO lineage without that fine-tune is too weak to add to the vote.
- Check e014's recall on arms < 60 px against e006 (`code/ana_len.py`): if the own-length cap lifts it, fine-tune e010 on
  `rel13_t05_own20` as well.
- Harness config of the best: `code/cfg_X1.json` (`fuse_cpu` true only because our GPU share is tiny during training; at freeze
  set it false for speed and re-verify). Pruned regenerable caches (e008, 576, 896, e006/e012 @640) to keep pod disk free.

## Round 7 (orchestrator "round 4"; 2026-11-18, 18:57 to ~22:30 PST)

Start: e013 (l@640 rotation, seed 1) at epoch 20/30, e014 (own-length band cap, l@512) restarted at bs 8 at 18:54 PST (epoch 1/30).
Installed scikit-learn 1.5.2 in the pod venv (rescoring only).

Hypothesis 1 (learned rescoring): the fused vote score is one number; per-member-group scores, agreement, geometry relative to the crop
(length / median arm length, base and tip distance to the animal centre) and overlap with higher-scored clusters (duplicates) should
separate true arms from false ones better. `code/clusters_dump.py` dumps every X1 vote cluster (no conf cut; same clustering as
`vote_fuse`; IoU now an exact sparse product on the host) with features and centreline (`runs/rescore/X1.pkl`, 6579 clusters);
`code/rescore.py` labels clusters by the scorer's matching, trains a classifier with 5-fold GroupKFold by split_group_id and scores
out-of-fold probabilities only. Baseline check: vote s >= 0.175 reproduces 0.7971 exactly. Candidate ceiling at mconf 0.12: 4019 of
4801 GT arms (recall 0.837).

| exp | what | val P / R / F1 | decision |
|---|---|---|---|
| X1_rescore_lr | logistic regression, score-order labels, oof, thr 0.45 | 0.880 / 0.727 / 0.7962 | below the vote score; distance-order labels 0.7934 |
| X1_rescore_hgb | gradient boosting, oof, thr 0.5 | 0.892 / 0.718 / 0.7953 | below; the vote score is already the best ranking of the candidates, the missing recall is absent candidates |

Hypothesis 2 (fourth lineage e013, l@640 from COCO with rotation, seed 1, 30 ep): a new strong lineage adds diversity to X1.
Collected by `code/r7_chain.sh` (copies final30.pt, caches 640/512 x 4 flips, sweeps member sets `sets/W*.json`).

| exp | what | val P / R / F1 / gF1 | decision |
|---|---|---|---|
| e013_final30 | single pass, conf 0.2 | 0.849 / 0.700 / 0.767 / 0.677 | weaker than e006 (l@512 same recipe minus rotation, 0.777) and e010 (0.781); mask mAP50 0.661 at ep29 |
| e013_tta4vote | @640, 4 flips | F1 0.780 | e010 TTA4 0.789 |
| e013_2scale_tta4 | @640 + @512, 4 flips each | F1 0.785 | |
| X1_plus_e013 | X1 + e013 @640 x4 (20), conf 0.15 | 0.850 / 0.751 / 0.7975 / 0.713 | +0.0004 over X1 = noise, 25 % more cost: not adopted |
| X1_plus_e013_2scale | X1 + e013 2-scale (24), floor 0.15 | F1 0.7953 | no gain |
| X1_plus_e013_confw | 20 members, conf {0.125, 0.14} x weights {equal, e013 x0.5} | best 0.7971 | flat |
| X1_floor08 | X1 with member mask floor 0.08 instead of 0.12, conf 0.175 / 0.2 | 0.868 / 0.737 / 0.7970 / 0.710 | = X1: the floor does not limit the candidates |

Same pattern as e011: a from-COCO lineage without the low-lr fine-tune is ~0.01 weaker per model and does not lift the vote.
So e013 now gets that fine-tune: **e015** = e013 final30 + 12 epochs, l@640, AdamW lr0 5e-4 -> lrf 0.05, no warmup, degrees 180,
mosaic 0, seed 3, bs 8 (`code/r7_ft.sh`, log `logs/e015.log`; started 21:05 PST, epoch 1 mask mAP50 0.630, e010 at its epoch 1 0.641).

Findings this round: (1) the vote score is already the best ranking of the ensemble's candidates: two learned rescorers (29 features,
grouped CV) score 0.795-0.796 vs 0.7971, so no post-processing lever is left on the candidate side; (2) the candidate ceiling is
recall 0.837 (4019 / 4801 GT arms have a matching cluster at the X1 floor), the missing 16 % are arms no member proposes; (3) a fourth
lineage straight from COCO (e013) does not help; only fine-tuned lineages as strong as e007/e010 might. Best stays X1 (0.7971).

GPU wall time (shared A40, rough): rounds 1-6 ~41.5 h; round 7 ~5 h (e013 end 2.0, e014 2.5, e015 0.4, caches/sweeps 0.3) = **~46.5 h**.

Running at the end of round 7 (~21:40 PST), in tmux on pose-c (our GPU ~17-20 GB):
- **e014** (own-length band cap, l@512 from COCO, rotation, seed 2, 30 ep): epoch ~17/30 at ~5-6 min/epoch, ETA ~22:45 PST, log `logs/e014.log`.
- **e015** (e013 low-lr rotation fine-tune, 12 ep): ETA ~23:00 PST, log `logs/e015.log`; `r7_ft.sh` copies `final12.pt` when done.
- **r7_next** chain (`code/r7_next.sh`, log `logs/r7_next.log`): when e014 ends it copies `final30.pt`, caches 512/640 x 4 flips,
  scores single pass (`logs/r8_e014single.log`), short-arm recall by length (`logs/r8_e014_len.txt`, compare with e006's ana_len:
  < 30 px 0.23, 30-60 0.51), and sweeps `sets/V0` (e014 2-scale), `V1` (X1 + e014@512 x4), `V2` (X1 + e014 2-scale); then waits for e015 and
  sweeps `U0` (e015 2-scale), `U1` (X1 + e015@640 x4), `U2` (X1 + e015 2-scale), `U3` (X1 + e015 + e014 2-scale, 32 members).
  Results: `logs/r8_*.log` (grep F1), prediction/metrics files `runs/ens/sweep/r8_*`.

## Next round (8)
- Read `logs/r7_next.log` and `logs/r8_*.log`; log every sweep in results.jsonl (metrics in `runs/ens/sweep/r8_*.metrics.json`).
- If any U/V set beats X1 by >= 0.002, write its harness config (`code/mkcfg.py sets/<n>.json code/cfg_<n>.json <conf> <floor>`, then
  set `fuse_cpu` true) and verify with `harness/run_predictor.py`.
- If e014's short-arm recall clearly beats e006's, fine-tune e010 on `datasets/rel13_t05_own20` (e010 recipe, 10-12 ep).
- At freeze: X1 config with `fuse_cpu` false for speed (re-verify), or the cheaper 8-member `cfg_ens7_10_tta4.json` (0.7924).

## Round 8: freeze (orchestrator "round 5"; 2026-11-18, 21:35 PST to ~22:45 PST)

Stopped our tmux sessions on pose-c at 21:37 PST (dlc and classical sessions untouched): **e014** (own-length band cap, l@512,
epoch 17/30, mask mAP50 0.576 at epoch 16) and **e015** (low-lr rotation fine-tune of e013, epoch 3/12, mAP50 0.630 at epochs 1-2),
plus the queued `r7_next` chain (it had not run any sweep). Both runs are **not finished and never scored**; logged in results.jsonl
with val null. Their last.pt files stay in `runs/e014`, `runs/e015`.

Frozen method = X1 (best.json). `final/` (local and `/workspace/pb/methods/armseg/final/`): `predictor.py`, `config.json`,
`setup_env.sh` + `requirements.lock.txt`, `README.md`, `weights/` (e007_final16.pt 23 MB, e010_final14.pt 63 MB, copied locally),
`train_code/`. Changes from `code/predictor.py`, inference only: weight paths relative to /workspace/pb; members that share
(weights, imgsz) run as one batched call over their 4 flips (`group_members`, `chunk` 64); vote fusion on the GPU
(`fuse_cpu` false; dense 0/1 IoU product on the GPU, exact, with the sparse host product as fallback above 2 GB).
Checks on 24 val crops: with `group_members` false and `fuse_cpu` true the final predictor is bit-identical to the dev code;
GPU fusion alone moves some line points by up to 1.2 px (score-tie order), grouping by up to 4 px (FP16 batch numerics); same
number of lines everywhere. `setup_env.sh` tested into a scratch venv on pose-c: identical predictions to the dev venv (then removed).

| exp | what | val P / R / F1 / gF1 | decision |
|---|---|---|---|
| **final_X1_harness** | harness/run_predictor.py + final/predictor.py + final/config.json, batch 8 | **0.858 / 0.744 / 0.7968 / 0.713**, 3-7 0.641, 8-12 0.758, 13+ 0.917, Chamfer 2.745 | frozen; within 0.0003 of best.json (0.7971); 478 crops in 450 s on the contended A40 (dev code: 776 s) |

Preliminary timing: `final/prelim_timing.json`: batch 1 0.90 crops/s (p50 1106 ms), batch 8 1.07, batch 32 1.01 ( A40 shared with 3 dlc trainings at 100 % utilisation, GPU log
`final/gpu_during_bench.log`), so it is a lower bound on speed.

GPU wall time (shared A40, rough): rounds 1-7 ~46.5 h; round 8 ~1.3 h (e014/e015 tails 0.3, verification and timing 1.0) = **~48 h**.

## Final readout (2026-11-19): single-pass variant and test predictions

Frozen version unchanged. Single-pass variant `final/config_single.json`: one network evaluated once per crop (e007_final16,
yolo26s-seg @768, no flips, no ensemble, one scale), same post-processing as the frozen config (vote fusion with one member =
greedy mask NMS IoU 0.3, member floor mconf 0.12, centreline extraction, far-base filter 3x + 10 px). Keep threshold chosen
on val from a sweep of 4 model/size choices (e007 @768/@640, e010 @512/@640) x conf {0.15, 0.2, 0.25, 0.3} (+0.175/0.225
for the two best): e007 @768 conf 0.2 is best, **P 0.840 / R 0.732 / F1 0.782 / gF1 0.698**, 3-7 0.601, 8-12 0.743, 13+ 0.915,
Chamfer 2.91 px (e010 @512 conf 0.2: 0.7817). Frozen 16-pass X1 re-scored from `final/val_preds.json`: F1 0.7968.
Test predictions (553 label-free crops, not scored): `final/test_preds.json` (frozen) and `final/test_preds_single.json`.
Val predictions: `final/val_preds.json`, `final/val_preds_single.json`. Sweep outputs in `scratch/single_sweep/`.

## Final readout (2026-11-19, later): base version

The paper reports base performance only (one trained model, one pass per crop). The single-pass sweep above covered e007 and
e010 only; e012_final12 had the best development single-pass F1 (0.7822), so it was swept too through final/predictor.py
(@768 and @640, conf 0.15/0.175/0.2/0.225/0.25; `scratch/base_sweep/`, 10 rows in results.jsonl). Best: e012 @768 conf 0.175,
F1 0.7824 (P 0.827 / R 0.743 / gF1 0.697), vs e007 @768 conf 0.2 0.7820: a tie within noise, picked by the val-F1 rule.
**Base version** = `final/config_base.json` + `final/weights_base/e012_final12.pt` (local and pod), FP16. Harness run:
**P 0.827 / R 0.743 / F1 0.7824 / gF1 0.697**, 3-7 0.620, 8-12 0.749, 13+ 0.900, Chamfer 2.92 px (`final/val_metrics_base.json`).
Test predictions (553 uids, not scored): `final/test_preds_base.json`. `config_single.json` / `*_single.json` (e007) are kept
but superseded by the base files. Frozen config.json and weights/ unchanged. GPU ~0.2 h.
