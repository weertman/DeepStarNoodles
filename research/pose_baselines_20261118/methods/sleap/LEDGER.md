# SLEAP baseline ledger

Tool: **sleap-nn 0.3.5** (PyTorch backend of SLEAP; sleap-io 0.9.5, torch 2.15.0+cu132), venv on pose-b at
`/workspace/pb/methods/sleap/venv` (installed with uv; `code_freeze.txt` there has every pinned version).
skia needs libEGL/libGL: the Ubuntu debs were extracted into `/workspace/pb/methods/sleap/syslib/root` and put
on `LD_LIBRARY_PATH` by `code/env.sh` (no system change). The pod's system python3 lacks scipy, so `score.py`
runs under the venv python (same script, same data).

## Task encoding
- Skeleton: chain of K nodes n0 (base) -> n{K-1} (tip); every annotated arm = one untracked instance.
  Nodes at equal arc length along `arms_raw` (`code/convert.py`). Images referenced as PNG (ImageVideo).
- Output: polyline through the visible nodes in order (optionally Chaikin / Catmull-Rom smoothed),
  optional near-duplicate suppression (`code/predictor.py`, harness interface).

## Engineering notes (round 1)
- The pod's cgroup quota is ~7.6 CPUs. sleap-nn builds confmaps/PAFs per instance on CPU (0.27 s per crop
  with ~11 arms), so the GPU sat idle. `code/fastmaps.py` swaps in vectorized versions that give the same
  targets (max abs diff 2e-7, checked against the originals); 48 ms per crop afterwards and the GPU runs at ~100%.
- sleap-nn conventions: the confmap `sigma` is multiplied by `output_stride` (sigma 2.5 @ stride 2 = 5 px);
  the PAF Gaussian is applied to the *squared* point-edge distance (upstream quirk), so PAF sigma 40 has its
  half-max at ~7.7 px.
- `code/train.py` calls ModelTrainer directly, which skips the CLI's post-training inference on all of train.

## Experiments
(see results.jsonl for full metrics)

| exp | what | val P | val R | val F1 | gF1 | decision |
|---|---|---|---|---|---|---|
| bu_k8_v1@e14 | bottom-up K=8 UNet32, snapshot epoch 14, default grouping | 0.433 | 0.319 | 0.368 | 0.303 | first end-to-end; arms split into 2-4-node fragments |
| bu_k8_v1@e14 sweeps | same snapshot: pt 0.1 / min_line_scores 0.05 / min_nodes 3-4 | | | 0.38-0.42 | | lower peak and line thresholds help |
| td_k8_v1@cen16_ci10 | top-down K=8 (centroid n4 + CI crop 256), early snapshots, thr 0.2/0.2 | 0.731 | 0.342 | 0.466 | 0.360 | under-detects (4.7 arms/crop vs 10) |
| td_k8_v1@cen16_ci10_c0.1 | same, thresholds 0.1/0.1 | 0.575 | 0.463 | 0.513 | 0.443 | |
| bu_k8_v1@e33_tuned | BU epoch 33, pt 0.1, ml 0.05, min_score 1.5, min_nodes 5 | 0.716 | 0.464 | 0.563 | 0.488 | instance score threshold is the main precision knob |
| (merge) | fragment merging post-proc (join chain pieces with consistent gap/direction) on e33 | 0.715 | 0.466 | 0.564 | 0.489 | +0.0005, not adopted: fragments are not the main loss |
| bu_k8_cnxt_v1 | BU with ImageNet ConvNeXt-Tiny (87.9 M params) | | | | | **OOM** at batch 16 and 8 with ~10 GB free (3 jobs on GPU); retry when GPU frees |
| bu_k8_v1@e54_tuned | BU epoch ~54 (still training), same post-proc | 0.735 | 0.507 | 0.600 | 0.524 | improving with training |
| **td_k8_v1@cen48_ci30_tuned** | TD centroid ep ~48 + CI ~30k steps, thr 0.1/0.1, min_score 0.15, dedup 10 px, min_nodes 4 | 0.765 | 0.572 | **0.655** | 0.564 | **best so far** (best.json); both models still training |

| **td_k8_v1@cen61_cifinal_tuned** | TD: centroid ep ~61 (training) + CI finished (40k steps), same post-proc | 0.798 | 0.570 | **0.665** | 0.566 | **best of round 1** (best.json), chamfer 3.04 px |
| td_ci_k8_cnxt_v1 | CI with ImageNet ConvNeXt-Tiny, crop 256, lr 1e-4 | | | | | OOM at batch 16 (needs >11.4 GB); running since 01:57 PST at **batch 8** with expandable_segments (~7 GB) |
| (td sweep) | same TD snapshot: keypoint thr 0.05 vs 0.1 vs 0.2, Catmull-Rom smoothing | 0.767 | 0.574 | 0.657 | 0.567 | replicated scorer only; +0.002, smoothing no help; keep 0.1 config in best.json |

Total pod GPU wall time in round 1: ~2.8 h (one A5000 shared by up to 3 trainings + evals).
Round 2: ~2.8 h more (02:00-04:50 PST; 3-4 trainings sharing the GPU). Total ~5.6 h.

## Diagnosis (round 1)
- No systematic coordinate offset (mean pred-GT offset 0.03 px on matched arms).
- Of the GT arms that are missed, many have a prediction 8-20 px away (~1500 of 4801): the error is spread along the
  whole arm (median GT->pred distance base 15, mid 10, tip 10 px), and predicted length ranges 0.5-1.5x GT,
  so localisation and the extent of each arm, not grouping alone, is what costs recall. Short arms (<50 px) are
  recalled worst (TD 0.19, BU 0.34 at the early snapshots).
- TD at an early snapshot: 59% of missed GT arms had no prediction within 16 px (centroid misses); a lower
  centroid threshold plus an instance-score filter and dedup recovers part of that.

## Round 2 (2026-11-18 02:00-05:30 PST)

### Diagnosis first
- Representation ceiling: GT arms resampled to K=8 nodes score F1 1.0, Chamfer 0.42 px -> K is not limiting.
- **Oracle: the centered-instance (CI) model given ground-truth n4 anchors scores F1 0.888** (P=R, gF1 0.858,
  Chamfer 2.61) vs 0.68 with predicted centroids -> the centroid stage is the bottleneck (`code/oracle.py`).
  Per-node CI error with GT anchors (median px): n0 9.7, n1 7.4, n2 5.3, n3 2.9, n5 2.7, n6 4.0, n7 5.0 (base worst).
- Centroid stage alone (`code/cen_eval.py`, Hungarian match of predicted anchors to GT nodes): the n4 UNet
  (scale 1, final) finds only 56% of anchors within 10 px and 75% within 20 px (thr 0.05). The arm midpoint is
  poorly defined along the arm; peaks are weak and smeared.
- Failure images (`code/viz.py`): whole groups of short/foreshortened arms get no centroid; ghost centroids
  between arms give phantom arms.

### Experiments
| exp | what | val P | val R | val F1 | gF1 | decision |
|---|---|---|---|---|---|---|
| td_k8_v1@cenfinal_cifinal_tuned | centroid UNet32 finished (80 ep) + CI final, r1 post-proc | 0.787 | 0.598 | 0.679 | 0.594 | harness |
| td_k8@cenfinal_sweep | same, sweep thr/min_score/dedup | 0.784 | 0.604 | 0.682 | 0.596 | sweep only |
| td_ci_k8_v1_ft | CI fine-tuned from best.ckpt, lr 1e-4 cosine, 20 ep (val loss 0.000508 -> 0.000405) | | | | | finished 04:18 PST, best epoch 19 -> snap/r2_cift_final |
| td_k8@cenfinal+cift_e9_sweep | old centroid + CI ft epoch 9 | 0.797 | 0.614 | 0.694 | 0.609 | CI ft alone: +0.012 |
| td_cen_k8_s05_v1 | centroid n4 UNet32 at input scale 0.5 (bigger relative RF), sigma 6 px orig | | | | | anchors R@10 0.53 at ep~50: no better than scale 1; **killed** at ep ~85 (snap/td_cen_k8_s05_v1_killed) |
| td_centip_k8_s05_v1 | centroid on the TIP n7, UNet32, scale 0.5 | | | | | **anchors R@10 0.73 / R@20 0.83** (vs 0.56/0.75 for n4): tip is far better localised; running; needs a tip CI |
| td_cen_k8_cnx_s05_v1 | centroid n4, ImageNet ConvNeXt-Tiny, scale 0.5, lr 1e-4 (13 GB at batch 16) | | | | | anchors P@20 0.86 vs 0.66 for UNet at same R; ~430 s/epoch shared; running |
| **td_k8@cnx_s05_e10+cift_e9_tuned** | ConvNeXt centroid ep~10 + CI ft ep~9; thr 0.05/0.1, min_score 0.2, dedup 8, min_nodes 3 | 0.850 | 0.627 | **0.7215** | 0.647 | **best** (harness), Chamfer 3.14, by count 0.576/0.679/0.839 |
| **td_k8@cnx_s05_e13+cift_final_tuned** | ConvNeXt centroid best.ckpt epoch 13 + CI ft finished (best ep 19); same post-proc (sweep re-chose it) | 0.840 | 0.659 | **0.7384** | 0.671 | **best of round 2** (harness, best.json), Chamfer 3.11, by count 3-7 0.604 / 8-12 0.700 / 13+ 0.848 |
| bu_k8_v1@e73_tuned | bottom-up UNet, best.ckpt epoch ~73 (run stopped), r1 post-proc | 0.762 | 0.528 | 0.624 | 0.539 | final BU number; TD is +0.11 |
| td_citip_k8_v1 | CI anchored on the tip, crop 384, UNet32, 30x1000 steps, ~500 s/epoch shared | | | | | started 03:34 PST, running |
| td_k8@tip_centip_e112+citip_e4_sweep | tip pipeline: UNet tip centroid ep 112 + tip CI at epoch 4 | 0.144 | 0.159 | 0.151 | 0.162 | CI far too early (only nodes near the tip pass threshold); re-evaluate next round |
| td_centip_k8_s05_v1 | (cont.) | | | | | stopped at epoch 131 to free GPU, snap/td_centip_k8_s05_v1_stopped |
| td_centip_k8_cnx_s05_v1 | tip centroid with ImageNet ConvNeXt-Tiny, scale 0.5, batch 8, lr 1e-4 | | | | | started 04:36 PST, running |
| td_ci_k8_cnxt_v1 (r1) | ConvNeXt CI | | | | | killed at start of r2 (CI is not the bottleneck; GPU needed) |
| bu_k8_v1 (r1) | bottom-up UNet | | | | | killed at epoch ~73 (TD clearly ahead); snap/bu_k8_v1_r2 |

Notes on round 2 results
- ConvNeXt centroid (+0.028 at equal CI) and the CI fine-tune (+0.012) both help; together 0.665 -> 0.738.
- Remaining misses of the best model: 45% of missed GT arms have no prediction within 16 px (centroid misses);
  recall by GT length 0-50 px 0.38, 50-100 0.62, 100-150 0.75, 150+ 0.70. Predicted arm length matches GT.
- The pod has ~7.6 CPUs and load ~29 with 4 jobs, so every job runs slower than its GPU share.

## Running at end of round 2 (tmux on pose-b; collect next round)
- `cencnx`: runs/td_cen_k8_cnx_s05_v1 (n4 ConvNeXt centroid, max 150 epochs, patience 12, ~460 s/epoch shared;
  best.ckpt epoch 13 at 04:25 PST). Snapshot best.ckpt, then sweep with `code/sweep.py` against snap/r2_cift_final.
- At 04:45 PST snap/r2_cnx_late2 = ConvNeXt n4 centroid best.ckpt epoch 20 (val loss 0.00195 vs 0.00206 at epoch 13);
  its eval with snap/r2_cift_final (code/evalcfg/td_r2_cnxlate2_ciftfinal.json) OOMed with three trainings on the GPU: run it first next round.
- `citip`: runs/td_citip_k8_v1 (tip CI crop 384, max 30 x 1000 steps, ~500 s/epoch; epoch 4 at 04:25 PST).
  Check its ceiling first: `python code/oracle.py gtcen --ci <snap> --out x.json` (+ score.py), then pair with a tip centroid.
- `centipcnx`: runs/td_centip_k8_cnx_s05_v1 (tip ConvNeXt centroid, batch 8, max 150 epochs).
- GPU memory is ~23.3 of 24 GB with these three: evaluate with batch_size 2-4 and PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,
  or after a job ends (two evals OOMed this round; trainings survived).
- Scripts: `code/cen_eval.py` (anchor P/R), `code/oracle.py` (repr ceiling, GT-anchor CI ceiling), `code/viz.py`
  (failure images), `code/sweep_r2_late.sh` (snapshot + sweep template). Do not use `pgrep -f sweep.py` inside a
  shell whose own command line contains "sweep.py" (it matches itself; cost 20 min this round).

## Next ideas (after round 2)
- Tip-anchored top-down: tip anchors are much easier to find (R@10 0.73 vs 0.56). If the tip CI's GT-anchor ceiling
  approaches the n4 CI's 0.89, pair it with the ConvNeXt tip centroid.
- ConvNeXt centered-instance model (n4, batch 8) once GPU memory allows; CI ceiling is 0.89 with UNet.
- Union of the n4 and tip pipelines with dedup (both are standard SLEAP top-down models; post-processing only).
- Centroid: larger sigma or stride-1 output; ConvNeXt at scale 0.75; more epochs (val loss still falling).
- Short arms (<50 px) are recalled worst (0.38).

## Round 3 (2026-11-18 04:45-08:15 PST)

### Collected from round 2
- `cencnx` (n4 ConvNeXt-T centroid, scale 0.5): val loss flat from epoch 20 (0.00207), lr halved at 29; stopped at
  epoch 31, best.ckpt epoch 29 -> snap/r3_cnx_b. Epoch 20 (snap/r3_cnx_a) + cift_final: **harness F1 0.7501**;
  epoch 29: 0.7566 (sweep).
- `citip` (tip-anchored CI, crop 384) at epoch 8: GT-tip-anchor ceiling only **0.475** (vs 0.888 for the n4 CI):
  predicting a whole arm from its tip is much harder. Tip pipeline dropped; citip and centipcnx stopped.

### Diagnosis
- CI robustness to anchor error (`oracle.py gtcen --jitter/--along`, GT anchors moved by a fixed distance):
  0 px 0.888, 5 px random 0.878, **10 px random 0.713**, 10 px along the arm 0.878, 20 px along 0.729.
  An anchor beside the arm is fatal; one shifted along it is not.
- Anchors of the e20 ConvNeXt centroid: R@10 0.62, R@20 0.775 (P 0.84), 4434 anchors for 4801 arms, nearly
  independent of the peak threshold (0.03-0.2). R@20 by arm length: 0-40 px 0.47, 40-70 0.70, 70-100 0.75,
  100-150 0.84, 150+ 0.85. Short arms lack anchors.

### Experiments
| exp | what | val P | val R | val F1 | gF1 | decision |
|---|---|---|---|---|---|---|
| td_k8@cnx_s05_e20+cift_final_tuned | ConvNeXt n4 centroid ep 20 + CI ft final; min_score 0.25, dedup 8, min_nodes 4 | 0.865 | 0.662 | **0.7501** | 0.674 | harness |
| centroid TTA x2/x4/x8 | average centroid confmaps over flips/rotations (grid-exact back-transform, `_TTA` in predictor.py) | | | 0.749-0.751 | | no gain |
| CI TTA x4 (+cen x4) | same averaging on the centered-instance model | 0.860 | 0.677 | 0.758 | 0.690 | +0.008 |
| centroid at inference scale 0.6 / 0.7 | model trained at 0.5 | | | 0.735 / 0.674 | | worse |
| td_ci_k8_jit03 | CI fine-tuned from cift_final with anchor jitter (translate aug +-11 px), 15 ep | 0.849 | 0.674 | 0.7516 | 0.670 | worse than cift_final (0.7566 same centroid); oracle 10 px random 0.766 vs 0.713 |
| td_ci_k8_jit06 | jitter +-22 px, epoch 7 | 0.831 | 0.611 | 0.704 | 0.625 | killed |
| td_k8@cnx_s05_e29+cift_final | centroid epoch 29 | 0.847 | 0.683 | 0.7566 | 0.684 | sweep; +CI TTA4 0.760 |
| peak thresholds | centroid 0.03/0.05/0.1 identical; CI 0.05 +0.001, CI 0.2 -0.011 | | | | | keep 0.05/0.1 |
| re-centering | second CI pass on crops re-centred at each predicted arm's arc-length middle (or n4); replace or union | | | 0.747 / 0.755 | | no gain |
| td_cen_k8_cnx_s075_ft | ConvNeXt centroid fine-tuned from r3_cnx_b at **input scale 0.75**, batch 8, lr 5e-5 cosine, 20 ep (17.8 GB) | | | | | running |
| td_k8@c075_e3+cift_final | its epoch 3 + cift_final; min_score 0.12 | 0.822 | 0.707 | 0.760 | 0.685 | sweep; +CI TTA4 0.764 |
| td_k8@c075_e11+cift_final | its epoch 11 (last.ckpt) | 0.829 | 0.702 | 0.7603 | 0.683 | sweep |
| td_k8@c075_e11+cift_final_tta_ci8 | + CI TTA x8 (full dihedral group); min_score 0.15, dedup 8, min_nodes 4 | 0.838 | 0.710 | 0.7683 | 0.697 | harness; CI TTA x2: 0.7671 (sweep) |
| **td_k8@cnx_s075_final+cift_final_ttaci8_tuned** | scale-0.75 centroid finished (epoch 19, last.ckpt) + cift_final + CI TTA x8; min_score 0.15, dedup 6, min_nodes 4 | 0.832 | 0.721 | **0.7726** | 0.699 | **best of round 3** (harness, best.json), Chamfer 2.89, by count 3-7 0.640 / 8-12 0.744 / 13+ 0.871 |

Notes on round 3 results
- Best: **td_k8@cnx_s075_final+cift_final_ttaci8_tuned, harness F1 0.7726** (P 0.832, R 0.721, gF1 0.699,
  Chamfer 2.89 px; by count 3-7 0.640 / 8-12 0.744 / 13+ 0.871); best.json. ~3.3 crops/s at batch 2 on a busy GPU.
  (Epoch-11 snapshot of the same centroid: 0.7683 harness.)
- What helped: longer centroid training (+0.0065), centroid at input scale 0.75 (+0.0035), CI test-time
  augmentation (x2 +0.007, x8 +0.008). What did not: centroid TTA, other centroid inference scales, anchor-jitter
  training of the CI, re-centring passes, peak thresholds.
- `_TTA` (predictor.py) maps each transformed output back on sleap-nn's stride grid exactly (checked with a
  synthetic blob, `code/test_tta.py`); without the half-pixel correction flipped passes shift peaks by stride-1 px.
- The pipeline is still centroid-limited: with GT anchors the CI scores 0.888; anchors exist (within 20 px) for
  only ~78% of arms and for under half of arms shorter than 40 px.

Round 3 pod GPU wall time: ~3.5 h (one A5000, 1-3 jobs). Total ~9.1 h.

## Running at end of round 3 (tmux on pose-b; collect next round)
- `cen075` finished at 07:52 PST (snap/r3_c075_final = its last.ckpt, now in best.json).
- `fin`: code/final_r3.sh is finishing the no-TTA sweep of snap/r3_c075_final (TTA 8: 0.7726 harness, TTA 2: 0.7690
  sweep, both logged): `bash code/best_of.sh sweeps/td_r3_c075final_cift_tta11.jsonl` and add it to results.jsonl.
- `cicnx`: runs/td_ci_k8_cnxt_r3 (ImageNet ConvNeXt-T centered-instance model, crop 256, batch 6, 40 x 1000 steps,
  ~5.6 GB, started 07:19 PST). Check its GT-anchor ceiling first (`code/oracle.py gtcen --ci <snap>` + score.py;
  UNet CI = 0.888), then pair with the best centroid (+ CI TTA).

## Next ideas (after round 3)
- ConvNeXt CI (running); fine-tune it at lr 1e-4 cosine as was done for the UNet CI (+0.012 there).
- Centroid for short arms: input scale 1.0 (batch 4, from the 0.75 weights), or a smaller confmap sigma at 0.75.
- Bottom-up and tip-anchored top-down are dropped (0.624 and a 0.475 ceiling).
- Final freeze: choose CI TTA x2 vs x8 by the speed/accuracy trade (x2 gives ~90% of the gain).

## Round 4 (2026-11-18 13:07-16:35 PST; the orchestrator calls this "round 2", a retry)
An earlier attempt at this round (08:10-10:50 PST) was interrupted before it updated the ledger; its leftovers are
collected here: the ConvNeXt CI run (`cicnx`) finished all 40 epochs, a crop-384 UNet CI fine-tune (`ft_ci384.sh`)
finished, and inference sweeps r4_inf.sh ran (CI crop override, multi-scale centroid). No tmux jobs were alive at 13:07.

### Collected / diagnosis
- GT-anchor ceilings (oracle.py gtcen, re-run now): **ConvNeXt-T CI 0.936** (gF1 0.916, Chamfer 2.06) vs UNet cift_final
  0.912 (gF1 0.885, Chamfer 2.39) vs crop-384 UNet CI ft 0.849. The ConvNeXt CI is the better second stage.
- Inference-time CI crop override (256-trained CI run on 320/384 crops): F1 0.06/0.02, broken, dropped.
- Multi-scale centroid union (0.75 model run at 0.75 and 1.0): 0.747 < 0.768 single scale; 0.5+0.75 crashed.
- Failure analysis of the new best (`evals_local/td_r4_cicnx_tta8_preds.json`): recall by original image size
  <150 px 0.50, 150-300 0.71, 300-600 0.84, >=600 0.83, while the GT-anchor CI recalls 0.86 / 0.96 / 0.96 / 0.95 there.
  Low-res upsampled crops (19% of GT arms) are where the pipeline loses most; 96 crops with recall < 0.5 hold 48% of FNs.
  Centroid anchors (`cen_eval.py --bysize 1`, r3_c075_final, thr 0.05): the count of anchors matches the GT
  count in every size class (883 vs 921 for <150 px) but only 45% are within 10 px for <150 px (62% <300,
  77% for larger crops). In blurry crops the anchors are there but misplaced, and the CI fails when an anchor is
  more than 10 px to the side of its arm.
  Of the 1267 missed arms: 723 have a prediction 8-16 px away, 296 one 16-30 px away, 248 none within 30 px.

### Experiments
| exp | what | val P | val R | val F1 | gF1 | decision |
|---|---|---|---|---|---|---|
| td_k8@cnx_s075_final+cicnx_final_notta_sweep | best centroid + ConvNeXt CI, no TTA | 0.840 | 0.730 | 0.7811 | 0.704 | sweep; +0.013 over UNet CI |
| (same) ttaci2 | CI TTA x2 | 0.839 | 0.730 | 0.7807 | 0.707 | sweep; no gain |
| **td_k8@cnx_s075_final+cicnx_final_ttaci8_tuned** | + CI TTA x8; min_score 0.15, dedup 6, min_nodes 3 | 0.848 | 0.737 | **0.7885** | 0.714 | **best** (harness, best.json), Chamfer 2.71, by count 3-7 0.669 / 8-12 0.761 / 13+ 0.880; 0.48 crops/s on a busy GPU |
| ens(cicnx+cift) | CI ensemble: confmaps of ConvNeXt and UNet CIs averaged (`ci_ensemble`), no TTA | 0.840 | 0.729 | 0.7804 | 0.707 | no gain; dropped |
| td_cen_k8_cnx_s10_ft | ConvNeXt n4 centroid fine-tuned from r3_c075_final at **input scale 1.0**, batch 4, lr 5e-5 cosine, 10 ep (`ft_cen10.sh`, ~12 GB) | | | | | ~35 min/epoch shared; **killed** at epoch 2 (snap/r4_c10_e1) |
| td_k8@cnx_s10_e1+cicnx_final_notta | that epoch-1 snapshot + ConvNeXt CI, no TTA | 0.848 | 0.683 | 0.7565 | 0.673 | worse than scale 0.75 (0.7811); anchors worse in every size class (R@10 <150 px 0.36 vs 0.45, 4404 vs 4729 anchors) |
| anchors of the scale-0.5 centroid by size | `cen_eval.py --bysize` on r3_cnx_b | | | | | R@10 <150 px 0.41 (0.75 model 0.45): a smaller scale does not help low-res crops either |
| recenter 2 / 1 | second CI pass at each predicted arm's middle, union / replace (ConvNeXt CI, no TTA) | | | 0.7804 / 0.7711 | | no gain (as in round 3) |
| td_ci_k8_cnxt_ft (12 ep) | cosine fine-tune of the ConvNeXt CI | | | | | killed after 1 epoch (too long for the round), restarted as ft6 |
| td_ci_k8_cnxt_ft6 | cosine fine-tune of the ConvNeXt CI from r4_cicnx_final, lr 1e-4 -> 1e-6, 6 ep, batch 6 (`ft_cicnx.sh`), val loss 0.000382 -> 0.000370 | | | | | finished (62 min alone), snap/r4_cicnxft6; GT-anchor ceiling **0.941** (gF1 0.926, Chamfer 2.01) |
| td_k8@cnx_s075_final+cicnxft6_notta_sweep | best centroid + CI ft6, no TTA | 0.844 | 0.734 | 0.7848 | 0.713 | sweep; +0.004 |
| **td_k8@cnx_s075_final+cicnxft6_ttaci8_tuned** | + CI TTA x8; min_score 0.15, dedup 6, min_nodes 3 | 0.850 | 0.739 | **0.7903** | 0.716 | **best of round 4** (harness, best.json), Chamfer 2.69, by count 3-7 0.669 / 8-12 0.763 / 13+ 0.883; 0.71 crops/s beside one training |
| (same) ttaci4 | CI TTA x4 | 0.849 | 0.738 | 0.7897 | 0.717 | sweep; x4 ~ x8 |
| **td_k8@cnx_s075_final+cicnxft6_ttaci8_pt05_tuned** | + CI peak threshold 0.05 (was 0.1) | 0.851 | 0.740 | **0.7914** | 0.716 | **best of round 4** (harness, best.json), Chamfer 2.69, by count 3-7 0.668 / 8-12 0.764 / 13+ 0.884 |
| td_cen_k8_cnxs_s075_v1 | ImageNet **ConvNeXt-Small** n4 centroid at input scale 0.75 from ImageNet weights, lr 1e-4 plateau, max 60 ep (`run_cencnxs.sh`, batch 4; batch 8 OOMed beside the CI run) | | | | | running (started 22:40 UTC = 14:40 PST), ~30 min/epoch shared; val loss 0.00149 -> 0.00134 (ep 1) -> 0.00127 (ep 3, 23:38 UTC); Tiny at 0.75 reached 0.00123; ~15 min/epoch once alone |

Notes on round 4 results
- Best: **td_k8@cnx_s075_final+cicnxft6_ttaci8_pt05_tuned, harness F1 0.7914** (P 0.851, R 0.740, gF1 0.716,
  Chamfer 2.69 px), up from 0.7726 (CI peak threshold 0.05 adds +0.001 to 0.7903). The whole gain is from the second stage: ImageNet ConvNeXt-T CI (+0.013 at no TTA), its cosine
  fine-tune (+0.004), CI TTA x8 (+0.006). Our pipeline: 0.801 / gF1 0.751.
- What did not help: CI ensemble (UNet + ConvNeXt), re-centring with the better CI, centroid at input scale 1.0
  (worse anchors), crop-384 CI, inference-time crop override, multi-scale centroid union.
- Remaining gap = centroid anchors on low-res, upsampled crops (orig < 300 px; 44% of GT arms): with GT anchors the
  CI recalls 0.86-0.96 there, the pipeline 0.50-0.71. Anchors there are about as many as arms but misplaced (> 10 px).

Round 4 pod GPU wall time: ~2.7 h (13:07-15:46 PST; A5000, 2-3 jobs). Total ~11.8 h (plus ~4 h GPU of the
interrupted first attempt at this round: ConvNeXt CI 3.5 h, crop-384 CI 0.8 h).

## Running at end of round 4 (tmux on pose-b; collect next round)
- `cencnxs`: runs/td_cen_k8_cnxs_s075_v1 (ConvNeXt-Small n4 centroid, scale 0.75, batch 4, max 60 epochs, plateau lr,
  early stop patience 12). Check anchors with `python code/cen_eval.py <snap> --thr 0.05 --tol 10 --bysize 1`
  (Tiny r3_c075_final: R@10 0.668 overall, 0.45 for <150 px) before pipeline sweeps with snap/r4_cicnxft6 + tta_ci 8
  (template code/evalcfg/td_r4_c075final_cicnxft6_tta8_pt05_best.json). If it plateaus above Tiny, a cosine fine-tune
  (as `ft_cen075.sh`) is the next step.

## Next ideas (after round 4)
- Centroid capacity: ConvNeXt-Small (running); SwinT (`swint`, ImageNet) as a different inductive bias.
- Low-res crops: the anchor (arc-length middle) is ambiguous on blurry arms; a second anchor model (n5 or n3) with its
  own CI, union + dedup, would give each arm a second chance (2 trainings, ~2 rounds).
- Final freeze: CI TTA x8 vs x4 vs none (0.7903 / 0.7897 / 0.7848 at CI threshold 0.1): x4 is the better speed trade.

## Round 5 (2026-11-18 15:46-19:00 PST; the orchestrator calls this "round 3")

### Collected
- `cencnxs` (ConvNeXt-Small n4 centroid, scale 0.75, ImageNet init, batch 4) still training: val loss 0.00149 (ep 0) ->
  0.00125 (ep 5) -> 0.001233 (ep 9; Tiny final 0.00123), ~12-15 min/epoch. Snapshots snap/r5_cnxs_e5, snap/r5_cnxs_b (ep 9).

### Failure cases (looked at, `code/viz_anchor.py`, low-res crops with most misses)
- Low-res crops (orig 90-170 px) are blobs: arms are a few blurry pixels wide, GT is the annotator's reading of them.
  Centroid peaks there sit between or beside arms; whole fans of short arms get one or two anchors.

### Experiments (no TTA unless noted; best centroid r3_c075_final + ConvNeXt CI r4_cicnxft6, peak thr 0.05/0.05)
| exp | what | val P | val R | val F1 | gF1 | decision |
|---|---|---|---|---|---|---|
| score_mode | instance score = centroid peak (sleap-nn default) / mean CI peak / product | 0.858 | 0.724 | 0.7857 | 0.710 | product 0.7857, centroid 0.7852, CI 0.7799: no real gain |
| anchor search r8 d6 | CI run from each peak + 6 anchors on an 8 px ring; per peak keep the most confident CI result ("best") or all + dedup | 0.797 | 0.734 | 0.7643 | 0.697 | worse; "best" 0.7551 (R 0.699): a shifted anchor gives a confident wrong arm, CI confidence cannot pick the anchor. Dropped; the 6/12 px x 8 run killed |
| union(Tiny 0.75, Tiny 0.5) | anchors of two centroid models, one CI pass, dedup | 0.860 | 0.724 | 0.7863 | 0.711 | +0.0006: both models miss the same arms |
| union(Tiny, Small e5 / e9) | same with the Small centroid | 0.836 | 0.738 | 0.7818 / 0.7840 | 0.712 | below Tiny alone (0.7857); dropped |
| union(TD best, BU e73) | add bottom-up arms > 25 px from every TD arm (`code/union_preds.py`) | 0.836 | 0.744 | 0.7873 | | vs 0.7914 TD alone: bottom-up adds few true arms |
| Small centroid e5 / e9 | ConvNeXt-Small centroid alone + CI | 0.831 | 0.711 | 0.7516 / 0.7662 | 0.698 | still improving; Tiny 0.7857 |
| td_ci_k8_cnxs_v1 | ConvNeXt-Small CI (ImageNet), batch 6, 30 x 1000 steps | | | | | started 00:38 UTC, **killed** after ~10 min to make room (GPU memory) for the degradation fine-tune |
| td_cen_k8_cnx_s075_deg | fine-tune of r3_c075_final with **resolution-degradation augmentation** (`code/degrade.py`: p 0.3, downscale 1.5-4x then upscale), lr 5e-5 cosine, 8 ep, batch 4 (`code/ft_cen075_deg.sh`; batch 6 OOMed) | 0.852 | 0.720 | 0.7803 | 0.707 | finished (snap/r5_deg_final). Epoch 2: 0.7809 (R 0.748, gF1 0.718), epoch 4: 0.7786. Anchors at epoch 2 no better on low-res crops (R@10 <150 px 0.415 vs 0.45). **No gain**; dropped |
| Small centroid e12 | ConvNeXt-Small centroid best.ckpt epoch 12 (val loss 0.001229) | 0.834 | 0.711 | 0.7673 | 0.694 | **stopped** at epoch 12 (snap/r5_cnxs_stopped): same val loss as Tiny but -0.018 F1; capacity is not the limit |
| td_ci_k8_cnxt_deg | ConvNeXt-T CI fine-tuned from r4_cicnxft6 with degradation aug, lr 5e-5 cosine, 5 x 1000 steps (`code/ft_cicnx_deg.sh`); best centroid, no TTA | 0.850 | 0.729 | 0.7850 | 0.705 | GT-anchor ceiling 0.9388 (ft6 0.941); pipeline = ft6 (0.7857); dropped (snap/r5_cideg_final = last.ckpt; its best.ckpt is the epoch-0 copy of ft6) |
| best + score_mode prod, CI TTA x8 | round-4 best with instance score = centroid x mean CI peak, min_score 0.1 (harness) | 0.868 | 0.727 | 0.7911 | 0.706 | = 0.7914 with the centroid score; no gain |

Notes on round 5 results
- **No improvement this round; best stays td_k8@cnx_s075_final+cicnxft6_ttaci8_pt05_tuned, harness F1 0.7914** (best.json unchanged).
- Everything aimed at the centroid stage failed: test-time anchor search (a shifted anchor yields a confident wrong arm,
  so CI confidence cannot choose the anchor), anchor unions of two or three centroid models (they miss the same arms),
  a ConvNeXt-Small centroid (same val loss as Tiny, -0.018 F1), resolution-degradation augmentation of the centroid
  (recall +0.02 early in training but precision -0.04; final -0.005) and of the CI (ceiling unchanged), adding
  bottom-up arms, and a CI-based instance score.
- Reading the failures: most remaining misses are on crops upsampled from 90-300 px originals where arms are a few
  blurry pixels wide; I do not see a SLEAP-side change that fixes the anchor placement there.
- predictor.py gained `anchor_search`, `as_select`, `score_mode`, `cen_union`, `ci_chunk` (all off by default except
  ci_chunk 48, which only splits the CI forward pass to bound GPU memory; results identical).

Round 5 pod GPU wall time: ~3.1 h (23:46-02:50 UTC; 2-3 jobs). Total ~14.9 h (plus ~4 h of the interrupted attempt).

## Running at end of round 5 (tmux on pose-b; collect next round)
- `cenmore`: runs/td_cen_k8_cnx_s075_more = second cosine cycle of the best centroid (from snap/r3_c075_final,
  lr 3e-5 -> 1e-6, 16 epochs, batch 4, `code/ft_cen075_more.sh`), started 02:49 UTC, ~10-12 min/epoch shared.
- `censig`: runs/td_cen_k8_cnx_s075_sig25 = same with centroid confmap sigma 2.5 (was 1.5, x stride 2), started 02:50 UTC.
- Evaluate each with `bash code/r5_un.sh <cfg>` (no TTA; compare with 0.7857 for r3_c075_final, sweep row
  td_k8@c075final+cicnxft6_notta_pt05_scoremode), template code/evalcfg/r5_deg_final_notta.json (change model_paths[0]);
  if better, harness with CI TTA x8 (template code/evalcfg/td_r4_c075final_cicnxft6_tta8_pt05_best.json).
  The sigma-2.5 model needs the peak threshold re-checked (wider peaks).

## Next ideas (after round 5)
- Collect the two centroid runs above (the last cheap centroid levers: longer training, confmap sigma).
- If neither helps, the method is at its plateau (~0.79): freeze best.json, choose CI TTA x4 vs x8 for speed, write
  predictor config for the final timing.

## Round 6 (2026-11-18 18:52-22:20 PST = 02:52-06:20 UTC; the orchestrator calls this "round 4")

### Collected
- `cenmore` (second cosine cycle of the best centroid) and `censig` (confmap sigma 2.5) had only just started. Both were
  killed to make room for the n5 runs: censig at once, cenmore after epoch 1 (~30 min/epoch shared, val loss 0.001256 vs
  0.001243 at init).

### Hypothesis: a second anchor node
n5 is 5/7 of the way along the arm, where neighbouring arms are further apart than at the middle (n4). Its anchors
should land beside the wrong arm less often. Also, 98% of val arms fit in a 256 crop around n5 (only 2.1% reach more
than 128 px from n5). So I trained an n5 top-down pipeline from the n4 weights (`code/ft_n5.sh`):
- centroid n5: from r3_c075_final, anchor n5, scale 0.75, lr 5e-5 cosine, 8 ep, batch 4 (snap/r6_cen5_final = best.ckpt, epoch 4).
- CI n5: from r4_cicnxft6, anchor n5, crop 256, lr 1e-4 cosine, 6 x 1000 steps, batch 6 (snap/r6_ci5_final).
- predictor.py: new `union` (a second complete pipeline config), with `union_mode` "pool" or "fill" and `union_sep`.
  sweep.py now has `--dump` (raw instances, pickled). `union_sweep.py` runs the union sweep on the pod (slow);
  `union_local.py` runs it on the local CPU (pytorch-cu124 env with CUDA_VISIBLE_DEVICES="", 12-14 threads).
  `_postprocess` now returns (score, arm) pairs and `_dedup` does the dedup; the refactored sweep reproduces 0.7914 exactly.

### Experiments (CI TTA x8 everywhere, thresholds 0.05/0.05)
| exp | what | val P | val R | val F1 | gF1 | decision |
|---|---|---|---|---|---|---|
| n4 best, score prod 0.05 | round-4 best pipeline, instance score = centroid x mean CI peak, min 0.05 | 0.831 | 0.757 | 0.7922 | 0.722 | sweep; +0.0008 |
| oracle CI n5 e1 / final | GT n5 anchors | | | 0.915 / **0.934** | 0.887 / 0.919 | n4 CI 0.941; n5 CI is about as good |
| anchors centroid n5 e1 / final | `cen_eval.py --anchor 5`, thr 0.05 | | | | | R@10 0.698 / 0.702 overall (n4 0.668); <150 px 0.52 / 0.52 (n4 0.45): n5 anchors are better placed |
| n5 pipeline e1+e2 | early snapshots | 0.827 | 0.724 | 0.7717 | 0.703 | sweep |
| pool union n4 + n5 e1e2 | all arms pooled, one dedup | 0.818 | 0.755 | 0.7849 | 0.716 | worse: the two pipelines' versions of the same arm are often >8 px apart and become FPs |
| fill union n4 + n5 e1e2 | keep n4 arms; add n5 arms >sep px from every kept arm | 0.850 | 0.743 | 0.7929 | 0.718 | sweep |
| **n5 pipeline final** | both n5 models finished; prod, min 0.1 | 0.866 | 0.719 | 0.7857 | 0.707 | sweep; alone, below n4 (0.7914) despite better anchors |
| **fill union n4 + n5 final** | n4 arms prod >= 0.07, plus n5 arms prod >= 0.125 >8 px from every kept arm | 0.837 | 0.757 | **0.7948** | 0.7245 | local sweep (fine grid flat 0.7943-0.7949) |
| **td_k8_union@n4best+n5final_fill_ttaci8_tuned** | the same through predictor.py (`union`, union_mode fill, union_sep 8), harness | 0.837 | 0.757 | **0.7948** | 0.7245 | **new best** (best.json), Chamfer 2.73, by count 3-7 0.669 / 8-12 0.768 / 13+ 0.888; 0.34 crops/s beside one training |
| bu_k8_cnxt_r6 | bottom-up with ImageNet ConvNeXt-T, batch 6, lr 1e-4 plateau, max 100 ep | | | | | started 04:48 UTC on the otherwise free GPU (~15 GB); collect next round |

Notes on round 6 results
- The n5 anchors are better placed (R@10 +0.03, +0.07 on originals under 150 px), but on its own the n5 pipeline scores
  0.786, below the n4 pipeline's 0.791. Its CI is a little weaker (ceiling 0.934 vs 0.941), and the arms it newly finds
  are offset by new misses.
- The union adds only ~110 n5 arms beyond the n4 arms and gains +0.003 F1 / +0.008 gF1. The two anchor nodes miss
  mostly the same arms, as did every earlier centroid union. It costs twice the inference.

Round 6 pod GPU wall time: ~3.4 h (02:52-06:15 UTC; 1-4 jobs). Total ~18.3 h (plus ~4 h from the interrupted attempt).

## Running at end of round 6 (tmux on pose-b; collect next round)
- `bucnx`: runs/bu_k8_cnxt_r6 is the bottom-up model with an ImageNet ConvNeXt-T backbone. It is the one model family
  not tried at full strength: the UNet bottom-up reached 0.624, and ConvNeXt added +0.028 / +0.013 to the two top-down
  stages. Batch 6, lr 1e-4 plateau, max 100 epochs, patience 15, ~17 min/epoch with the GPU nearly to itself.
  Val loss 0.00588 at epoch 0 and 0.00538 at epoch 1 (UNet BU: compare its training_log.csv).
  Evaluate it with the bottom-up post-processing (template code/evalcfg/bu_r2_e73.json: pt 0.1, min_line_scores 0.05,
  min_score / min_nodes sweep). Then evaluate it alone and as a third `fill` source: dump with sweep.py --dump and run
  union_local.py on the dumps.

## Next ideas (after round 6)
- Collect bucnx (above). It is the last untried standard SLEAP family. Its arms come from PAF grouping, not anchors,
  so it may miss different arms from the top-down pipelines.
- Freeze: best.json (n4 + n5 fill union, CI TTA x8). For speed, the single n4 pipeline is 0.7914 and the union with CI TTA x4 is untested.
  If the remaining rounds bring nothing, report plateau: the last two anchor-side ideas (centroid unions, n5) gave <= +0.0034.

## Round 7 (2026-11-18 21:25-00:50 PST = 05:25-08:50 UTC; the orchestrator calls this "round 5")

### Collected
- `bucnx` (bottom-up, ImageNet ConvNeXt-T) is still training: val loss 0.00588 (ep 0) -> 0.00492 (ep 3, 5); the UNet BU
  needed 70 epochs to reach 0.0053. best.ckpt epoch 5 -> snap/r7_bucnx_e5.

### Hypothesis: averaging independent views of the same arm
Of the arms the best union misses, most have a prediction 8-16 px away (round 4). If part of that error is noise
of one CI pass on one crop, averaging two predictions of the same arm made from different crops should turn some
near-misses into matches. Two ways to get a second prediction:
1. **merge**: the n5 pipeline already predicts most arms the n4 pipeline finds (4055 pairs within 8 px). Pair them,
   closest first, and average nodes (weights peak^g, n5 weight wb); then the round-6 fill.
   (`code/merge_local.py` offline on the round-6 dumps; `predictor.py` union_mode "merge"; offline and predictor
   code give the same 0.7973.)
2. **views**: after the normal top-down pass, run a CI again on crops centred at each predicted arm's own n4, n3.5
   and n4.5 (same CI), and the n5 CI at n5, n4.5, n5.5; average the candidates within T px of the original
   (`predictor.py` views + as_select "avg"; dumped with `code/dump.py`, swept with `code/avg_local.py`).

### Experiments (CI TTA x8, peak thr 0.05/0.05, score prod, min_nodes 3, dedup 6)
| exp | what | val P | val R | val F1 | gF1 | decision |
|---|---|---|---|---|---|---|
| n4 alone, prod >= 0.07 | reference (offline) | 0.848 | 0.747 | 0.7944 | 0.721 | (harness best of round 4 with centroid score: 0.7914) |
| merge n4+n5, T 8, g 2, wb 0.5 | node-wise average of paired arms + fill | 0.839 | 0.760 | **0.7973** | 0.7286 | offline; 249 configs, surface flat 0.796-0.798; T=0 reproduces 0.7948 |
| views self x3 | n4 + 3 recentred CI passes, averaged (T 8, equal weights) | 0.851 | 0.750 | 0.7975 | 0.727 | offline; +0.003 over n4 alone; 4x CI cost |
| views, other subsets | only the n4 re-centre 0.7952; n5-CI views 0.7953; all 6 views 0.7958-0.7975 | | | | | the same-CI views are as good as the second model |
| views self x3 + n5 fill | | 0.840 | 0.760 | 0.7979 | 0.730 | offline; best number but 4x n4 CI cost plus the n5 pipeline |
| views + n5 merge | both averaging schemes | | | 0.7966 | | they fix the same arms and do not stack |
| bu_k8_cnxt_r6@e5 | bottom-up ConvNeXt-T, epoch 5, pt 0.1, min_line_scores 0.05, min_score 2.0, min_nodes 5 | 0.853 | 0.588 | 0.6961 | 0.601 | sweep; UNet BU final 0.624; still training |
| merge + BU e5 fill | BU arms added > sep px from every kept arm | 0.839 | 0.760 | 0.7976 | 0.729 | adds 2 arms; bottom-up finds nothing the top-down union misses |
| **td_k8_union@n4best+n5final_merge_ttaci8_tuned** | the merge union through predictor.py (union_mode merge, merge_T 8, merge_g 2, merge_wb 0.5, union_sep 8), harness | 0.839 | 0.760 | **0.7973** | 0.7286 | **new best** (best.json), Chamfer 2.69, by count 3-7 0.673 / 8-12 0.773 / 13+ 0.888; same models and cost as round 6 (0.33 crops/s beside one training) |

Notes on round 7 results
- Best: **td_k8_union@n4best+n5final_merge_ttaci8_tuned, harness F1 0.7973** (P 0.839, R 0.760, gF1 0.729), up from 0.7948;
  ours 0.801 / gF1 0.751. Averaging two predictions of the same arm helps (+0.0025 to +0.003), whether the second one
  comes from the n5 model or from the same CI on a recentred crop, but the two kinds do not stack, so this source of
  error is used up. I chose merge over views + fill (0.7979 offline): the gap is ~5 arms, and views cost 4x the n4 CI.
- I counted FPs of the new best: 2 of 702 lie inside `ignore` polygons (neighbouring stars are not the problem). 69% (3-7 arms)
  to 78% (8-12) of FPs are 8-16 px from a GT arm, and the nearest GT arm is mostly unmatched itself: one blurry arm is
  predicted a little off and costs a FP and a FN. 74% of 3-7-arm crops come from originals under 300 px.
- The ConvNeXt bottom-up model at epoch 5 already beats the finished UNet bottom-up (0.696 vs 0.624) but adds no arms
  to the top-down union.
- Code: predictor.py `views`/`as_select avg` and `union_mode merge`; `_postprocess` now returns (score, polyline, nodes,
  peaks) and `_dedup(full=True)` keeps them; union_sweep.py updated for the 4-tuples. New scripts: dump.py, merge_local.py,
  avg_local.py, fill3_local.py. All synced to the pod.

Round 7 pod GPU wall time: ~3.4 h (05:25-08:50 UTC; bucnx all round, the views dump 79 min, BU sweep, merge harness 24 min).
Total ~21.7 h (plus ~4 h of the interrupted attempt in round 4).

Note: at 07:29 UTC another process (not this agent) started `harness/run_predictor.py` with a copy of this predictor in
`/workspace/pb/clips/_work_sleap/` (tmux `clips_sleap`, ~4.6 GB). I left it alone.

## Running at end of round 7 (tmux on pose-b; collect next round)
- `bucnx`: runs/bu_k8_cnxt_r6 (bottom-up ConvNeXt-T), val loss 0.00455 at epoch 9, lr still 1e-4, ~17-25 min/epoch.
  For the record, give it a final bottom-up number: snapshot best.ckpt into snap/, write a config like code/evalcfg/r7_bucnx_e5.json
  (needs `"ci_chunk": 0` for bottom-up), and run sweep.py with the min_score/min_nodes grid from round 7. Then stop it.
  It will not change the best: bottom-up arms add nothing to the union.

## Next ideas (after round 7)
- Plateau: the last three rounds added +0.000, +0.0034, +0.0025. The anchor side (centroid unions, a second anchor node)
  and the localization side (averaging) are both used up; what is left is blurry low-res arms, where the annotator's
  reading is the GT.
- Freeze: best.json (merge union, CI TTA x8). For the timing table, also consider merge with CI TTA x4 (its harness
  run, code/evalcfg/r7_merge_tta4.json, ran out of GPU memory at 07:32 UTC beside bucnx and the clips job: rerun it;
  x4 ~ x8 for the single pipeline) and the single n4 pipeline at prod >= 0.07 (0.7944 offline, half the cost).

## Round 8: freeze (2026-11-19)
- Stopped my last running job: tmux `bucnx` (runs/bu_k8_cnxt_r6, bottom-up ConvNeXt-T), killed at 07:34 UTC,
  **not finished** (last known val loss 0.00455 at epoch 9; no final bottom-up number; results.jsonl
  `bu_k8_cnxt_r6@stopped_at_freeze`). `clips_sleap` is another process's job (not mine) and was left alone.
- Frozen: best.json `td_k8_union@n4best+n5final_merge_ttaci8_tuned` in `final/` (locally and on the pod):
  - `final/predictor.py`: the code path of `code/predictor.py` used by best.json, with the unused experimental
    options removed (two top-down pipelines n4/n5, CI TTA x8, prod score, dedup, merge union). sleap-nn
    `batch_size` raised from 2 to 32 (images per forward pass) so that harness batches are run as one batch; CI chunk 24.
  - `final/weights/`: the four `best.ckpt` with optimizer/scheduler state dropped (352 MB each, 1.4 GB), and
    `training_config.yaml` with the training-only init pointers set to null (`final/export_weights.py`).
    The state_dicts are unchanged (sha256 checked after the local copy).
  - `final/setup_env.sh` + `final/requirements.txt` (exact `uv pip freeze`, installed `--no-deps`) + `final/syslib_debs/`.
    Tested on pose-b into a scratch venv (`envtest/`): its freeze is identical, and the smoke test passed (uv cache warm).
- Reproduction through the harness (`final/verify_val.sh`, harness batch 8): **F1 0.7973, P 0.8386, R 0.7598,
  gF1 0.7286, Chamfer 2.693**, the same as best.json to 4 decimals (TP 3648 / FP 702 / FN 1153). Against the
  round-7 harness predictions, 4348 of 4350 arms are the same and in the same place. Two arms swap places, and
  the largest coordinate difference is 0.5 px, from GPU numerics with a different batch composition.
  predict 1348 s for 478 crops (0.35 crops/s, with another process's clips run on the GPU).
- Preliminary timing (`final/bench_prelim.sh`, first 160 val crops, OMP 4): batch 1 0.46 crops/s (p50 2.12 s,
  p90 3.33 s), batch 8 0.75, batch 32 0.75, load 8.6 s, peak 11.8 GB. Batch 1 shared the GPU with another process's
  clips run (until ~08:07:30 UTC); batches 8 and 32 had the GPU alone. GPU at 99-100% throughout: compute-bound
  (2 centroid passes per crop + 16 CI passes per arm, 88 M-param models, fp32). `final/prelim_timing.json`.
- Round 8 pod GPU wall time ~0.75 h (bucnx 07:00-07:34 counted in its row, val reproduction 23 min, timing 14 min,
  env test). Campaign total ~22.5 h over rounds 1-8, plus ~4 h of the interrupted round-4 attempt: ~26.5 h.
  Experiments logged: 96 (results.jsonl).
- Scratch venv `envtest/` (setup_env.sh test) deleted after the check.

## Final readout (2026-11-19, after the freeze; frozen best unchanged)
- **Single-pass variant** (`final/config_single.json` + `final/predictor_single.py`, which imports the frozen
  `final/predictor.py` unchanged): the frozen n4 pipeline only (same n4 centroid + n4 CI weights), CI TTA off
  (tta_ci 1), no n5 pipeline, no merge/union, one input scale. Each network runs once per input (the centroid once
  per crop, the CI once per anchor crop: SLEAP's standard two-stage top-down cascade).
  Thresholds chosen on val from one raw dump (`final/readout/`, `sweep_single.py`): peak thr {0.05, 0.1} x
  min_nodes {3, 4} x min_score {0, .05, .065, .07, .075, .08, .09, .1, .125, .15, .2} x dedup {5, 6, 7, 8} px.
  Chosen: peak 0.05, min_nodes 3, **min_score 0.075** (0.07 gives 0.7876), dedup 6.
  Harness val: **P 0.8396, R 0.7426, F1 0.7881, gF1 0.7176, Chamfer 2.787 px**; by arm count 3-7 0.661 /
  8-12 0.760 / 13+ 0.883 (TP 3565 / FP 681 / FN 1236). Frozen (2 pipelines x CI TTA x8): F1 0.7973.
  Speed on pose-b, GPU alone, harness batch 8: 478 val crops predicted in 55 s (~8.7 crops/s) against 1348 s
  for the frozen version (shared GPU then; 827 s for 553 test crops alone now, ~0.67 crops/s).
- **Test predictions (no labels, not scored)**: `final/test_preds.json` (frozen config.json, 553 uids, 5256 arms)
  and `final/test_preds_single.json` (553 uids, 5128 arms), from `harness/run_predictor.py --batch 8` on
  `/workspace/pb/test_public/crops.jsonl`.
- Val predictions kept: `final/val_preds.json` (= `final/val_check/preds.json`, the frozen config's scored run)
  and `final/val_preds_single.json` (`final/val_metrics_single.json`).
- GPU ~0.4 h (raw dump 2 min, test frozen 14 min, single val+test 2 min; sweeps on CPU).

## Base version for the paper (2026-11-19)
- Paper reports base performance only (one model, one pass per input, no TTA/ensemble/soup/multi-scale).
  Base = the single-pass n4 top-down pipeline (`final/config_base.json` = `config_single.json` settings,
  `final/predictor_single.py`, frozen n4 weights). It has the best single-pass val F1 of the trained models.
  n5 pipeline is 0.7857 even with TTA x8, and it was not re-run single-pass because the GPU was busy with the
  common timing benchmark.
- Val **F1 0.7881** (P 0.8396, R 0.7426, gF1 0.7176, Chamfer 2.787), fp32. `final/val_preds_base.json`,
  `final/test_preds_base.json` (553 uids) = copies of the `*_single` predictions; val re-scored on CPU, same result.
  No GPU used in this step (the pose-b GPU was running the common timing benchmark `bench5`, left alone).
