# Tip head track ledger (2026-11-25, GPU0 shared, CPUs 36-47)

Question: does a recall-oriented tip keypoint head (stride-4 heat, sigma 4 px, CenterNet penalty-reduced focal loss,
2-channel sub-pixel offsets, short-arm / crowded-tip up-weighting) find the tips Hydra misses, and does that raise
arm F1?

Rules kept: train on `data/train.jsonl` only; val (478 crops) for reporting and selection; no test file opened; nothing
edited outside this folder (CORE / core_snapshot / stage2 / keypoints code copied into `code/`).

## Code (`code/`)
- `tiplib.py`: dataset (harness 512 crops, published "moderate" augmentation + USB degrade p 0.4, the CORE functions),
  frozen published Hydra trunk (EMA weights, FPN stride-4 features), `TipHead` (copy of Hydra's
  GroupNormResidualConvHead, initialised from the published endpoint head's tip row), losses, decoding.
- `train_tip.py`: head training; val point metrics every epoch (EMA head); `launch.sh` wrapper.
- `evalpts.py` + `kp.py` (copy): keypoint track protocol (one-to-one matching, ignore-polygon drop, radii 2-8,
  threshold chosen on val by max F1@4).
- `dump_seeds.py`: tip seeds for val / train1000 from a head (or the published map) + val point report.
- `eval_seeds.py`: copy of `stage2/D_hydra/eval_d.py` (= stage2 `eval_tracer.py` + explicit caches) with external
  tip seeds for the published tracer (`--seeds DIR --seed-mode replace|union --seed-thr-plain --seed-thr-wide`);
  every Hydra map the tracer, rescorer and EndFix read stays the published one; the chain is refit on train1000 with
  the same seeding. `arm.sh` wrapper; `oracle.py` = WIDE-candidate oracle; `boot.py` copy (paired group bootstrap).

## Findings and experiments

### F0. CORE's `--endpoint-heatmap-loss modified_focal` has no positives (bug, found before any run)
`train.py: modified_focal_heatmap_loss` takes positives as `true.eq(1.0)`, but `dataset.rasterize_targets` draws each
tip Gaussian around the float tip coordinate, so the peak pixel is < 1 (checked: 569 tips on 50 train crops at
`--arm-tip-sigma 4` give 0 pixels equal to 1.0). The loss is then negatives-only divided by 1, i.e. it only pushes
the tip map down. The literal recipe of the plan (`--endpoint_only --endpoint-heatmap-loss modified_focal`) would
therefore train a collapsing tip map; it was not run. All focal losses below assign the positive to the pixel (or
stride-4 cell) nearest each tip and centre the Gaussian there (CenterNet).

### P0. Plumbing check of the seed evaluator (`runs_arm/plumb_published_replace`)
External seeds = the published tip map's own `find_peaks` (thr 0.05, NMS 4), replace mode, same thresholds 0.2 / 0.1:
chain P8 0.8762 R8 0.7709 F1@8 0.8202, F1@4 0.6092; plain 0.8015 / 0.5853 (stage2 `published_refit`: 0.8203 / 0.6091,
plain identical). The 0.0001 is EndFix refit noise. 1,674 s wall (GPU0 shared with 3 trainings + lab jobs).

### T1. Tip head on the frozen published trunk (8 epochs x 253 steps, batch 16, AdamW 3e-4, cosine, EMA 0.998)
Val tip points (kp protocol; published map reproduced by the `full` head at init: F1@4 0.571, = keypoints 0.570).
"R8 max" = recall@8 at the lowest threshold (0.02); "R8@P.854" = best recall@8 at precision@8 >= the published
map's precision at its F1@4 point.

| run | head / loss | epoch | thr | P4 / R4 / F1@4 | P8 / R8 / F1@8 | best F1@8 | R8 max | R8@P.854 | R8 short<40 / 40-80 | R8 crowd<10 / 10-20 |
|---|---|---|---|---|---|---|---|---|---|---|
| published tip map (peaks, NMS 3, centroid) | - | - | 0.55 | 0.657 / 0.504 / 0.571 | 0.855 / 0.655 / 0.742 | 0.744 | 0.805 | 0.656 | 0.298 / 0.475 | 0.287 / 0.519 |
| full_mse_s2_ctrl (control) | 512-px, published peak-weighted MSE, sigma 2, no weights | e03 | 0.55 | 0.660 / 0.508 / 0.574 | 0.853 / 0.656 / 0.742 | 0.743 | 0.806 | 0.572* | 0.310 / 0.474 | 0.297 / 0.517 |
| full_mse_s2_ctrl | same | e08 | 0.55 | 0.657 / 0.506 / 0.572 | 0.853 / 0.656 / 0.742 | 0.745 | 0.806 | 0.573* | 0.304 / 0.472 | 0.297 / 0.519 |
| full_focal_s4_w | 512-px, fixed focal, sigma 4, w = 1 + [len<80] + [nn tip<20] | e03 | 0.35 | 0.665 / 0.510 / **0.578** | 0.862 / 0.662 / 0.749 | **0.750** | **0.813** | **0.662** | 0.307 / 0.480 | 0.307 / 0.514 |
| full_focal_s4_w | same | e08 | 0.30 | 0.667 / 0.508 / 0.577 | 0.865 / 0.659 / 0.748 | 0.748 | 0.809 | 0.659 | 0.298 / 0.479 | 0.317 / 0.511 |
| s4_focal_s4_w | stride-4 heat + 2-ch offset (CenterNet), focal sigma 4 (1 cell), same weights | e00 (init, zero offsets) | 0.55 | 0.595 / 0.481 / 0.532 | 0.826 / 0.668 / 0.739 | 0.739 | 0.797 | 0.607 | 0.310 / 0.496 | 0.297 / 0.543 |
| s4_focal_s4_w | same | e08 | 0.50 | 0.665 / 0.495 / 0.567 | 0.874 / 0.650 / 0.746 | 0.750 | 0.801 | 0.651 | 0.298 / 0.467 | 0.277 / 0.478 |

(*) the control's precision@8 at thr 0.55 is 0.853, just under 0.854, so R8@P.854 falls to its thr-0.6 row; at equal precision the control equals the published map.

Reading: retraining only the tip head on the frozen trunk moves val tip detection by at most +0.007 F1@4, +0.006
F1@8 and +0.008 recall at any threshold (R8 max 0.805 -> 0.813). Short-arm and crowded-tip recall do not move
beyond +-0.02 (n = 352 / 101) despite the 2-3x up-weighting. The stride-4 CenterNet head with learned offsets ends
below the published 512-px map at 2-4 px (offset L1 fell from 0.50 to 0.24 on train while the val 2-px F1 stayed
0.28 vs 0.29): the extra localisation the offsets learn on train does not transfer. Train1000 at thr 0.2: published
R8 0.917, focal head 0.896 (P8 0.868); val R8 at its best is 0.81, so the trunk features of train are memorised and
a head trained on them gets almost no signal about the val misses. The missed tips are absent from the frozen
trunk's features; the loss / target shape / weighting is not what limits them.

### T1 arms: published tracer + stage-1 chain refit on train1000 (`code/eval_seeds.py`, `runs_arm/`)
Paired group bootstrap (180 groups, 2,000 draws; `code/boot.py`). "tiplog" = the head's 512-px tip logits replace
Hydra channel 9 everywhere (seeding, the tracer's dense input, rescore / EndFix features) on val AND train1000, i.e.
what a Hydra with only its endpoint head fine-tuned would give. "union" = published maps untouched; the head's seeds
farther than 4 px from every published seed are added to the tracer's seeds. Oracle = share of the 4,801 val GT arms
with a WIDE candidate within 8 px (published 0.8625; short arms < 80 px: 0.7624 of 1,376).

| run | tip source | seed thr plain / wide | chain P8 / R8 | chain F1@8 | chain F1@4 | plain F1@8 / F1@4 | oracle@8 (short) | WIDE cands val / train1000 | delta chain vs reference (CI95) |
|---|---|---|---|---|---|---|---|---|---|
| plumb_published_replace | published | 0.2 / 0.1 | 0.8762 / 0.7709 | 0.8202 | 0.6092 | 0.8015 / 0.5853 | 0.8625 (0.7624) | 6842 / 14627 | reference |
| tiplog_ctrl_e03 | control head (MSE sigma 2) | 0.2 / 0.1 | 0.8735 / 0.7694 | 0.8182 | 0.6080 | 0.8021 / 0.5855 | 0.8625 (0.7616) | 6821 / 14634 | -0.0020 [-0.0055, +0.0012] / -0.0012 [-0.0050, +0.0026] vs published |
| tiplog_focal_e03 | focal head | 0.2 / 0.1 | 0.8721 / 0.7696 | 0.8177 | 0.6039 | 0.8052 / **0.5964** | 0.8561 (0.7471) | 6266 / 13709 | vs control -0.0005 [-0.0042, +0.0035] / -0.0041 [-0.0085, +0.0007]; plain vs control +0.0031 / **+0.0109 [+0.0069, +0.0151]** |
| tiplog_focal_e03_eq | focal head | 0.13 / 0.08 (equal seed count) | 0.8756 / 0.7684 | 0.8185 | 0.6059 | 0.8017 / 0.5864 | 0.8617 (0.7594) | 6730 / 14359 | vs control +0.0003 [-0.0033, +0.0038] / -0.0020 [-0.0070, +0.0029]; plain +0.0009 [-0.0025, +0.0045] at 4 px |
| union_focal_e03 | published + focal-head seeds | 0.2 / 0.1 | 0.8756 / 0.7696 | 0.8192 | 0.6066 | 0.8012 / 0.5858 | 0.8640 (0.7660) | 7090 / 15025 | vs published -0.0010 [-0.0033, +0.0017] / -0.0026 [-0.0062, +0.0008] |

Reading: no arm gain. The plain decode's +0.011 at 4 px with the focal map is a threshold artefact: the focal map is
calibrated lower (its point F1@4 threshold is 0.35 vs 0.55), so at the tracer's fixed 0.2 it seeds 20% fewer arms (val
seeds >= 0.2: 4,879 vs 6,066), which raises plain precision (P8 0.820 -> 0.845) and lowers recall (R8 0.784 -> 0.769).
At an equal seed count (thresholds 0.13 / 0.08) the plain gain is +0.0009 [-0.0025, +0.0045]. Adding the head's
seeds to the published ones (union) raises the candidate oracle by 0.0015 (7 arms) and the final F1 not at all.

Missed-tip recovery (`code/missed_tips.py`): of the 1,019 val GT tips with no published seed >= 0.1 within 8 px
(499 on arms < 80 px), the focal head's seeds farther than 4 px from a published seed recover 29 at >= 0.1 (2.8%,
251 new seeds) and 79 at >= 0.05 (7.8%, 1,449 new seeds, so ~5% of the new seeds are tips); the MSE control head
recovers 32 / 70 (383 / 1,089 new seeds). The focal loss, sigma 4 and the up-weighting add nothing over more
training with the published loss.

### T2. Hydra fine-tune with the tip loss (FPN + all heads trained, DINOv3 backbone frozen; `code/hydra_ft.sh`)
Because a head on the frozen trunk cannot change what the features encode (T1), the same loss was given the FPN:
`code/pkg/deepstarnoodles` = copy of `core_snapshot` with (i) per-tip records (x, y, arm length, nearest other tip) in
the dataset item after augmentation, (ii) `_tip_focal` = fixed penalty-reduced focal on the 512-px tip logits (positive
= pixel nearest the tip, Gaussian sigma 4 around it, w = 1 + [len < 80] + [nn tip < 20]), added with weight 0.1
(`--tip-focal-weight 0.1 --arm-tip-loss-multiplier 0`, base keeps the published MSE). Recipe = stage2 D_hydra H3
without its sharper targets: from hydra.pt (EMA), 3 epochs x 508 steps, batch 8, lr 3e-5 (warm-up 100, cosine to
0.3x), EMA 0.995, published augmentation + degrade 0.4, embedding loss 0.5, seed 20261125. Control = same run with the
published losses only. ~25 min / epoch each (both together on the shared GPU0). Checkpoint evaluated: epoch_003
(final). Train / val loss (all terms): control 0.694 / 1.816, focal 0.794 / 2.021 (tip focal term train 1.04,
val 2.10: the same train-val gap as every other part of Hydra).

Val tip points (published-map protocol, NMS 3 + centroid):

| model | thr | P4 / R4 / F1@4 | P8 / R8 / F1@8 | best F1@8 | R8 max | R8 short<40 / 40-80 | R8 crowd<10 / 10-20 | missed-tip recovery at >= 0.05 / 0.1 (new seeds) | train1000 P8 / R8 at 0.2 |
|---|---|---|---|---|---|---|---|---|---|
| published | 0.55 | 0.657 / 0.504 / 0.571 | 0.855 / 0.655 / 0.742 | 0.744 | 0.805 | 0.298 / 0.475 | 0.287 / 0.519 | - | 0.779 / 0.917 |
| ftC_ctrl e3 | 0.55 | 0.659 / 0.505 / 0.572 | 0.853 / 0.654 / 0.741 | 0.745 | 0.807 | 0.304 / 0.475 | 0.297 / 0.519 | 52 / 22 of 1,019 (876 / 203) | 0.778 / 0.916 |
| ftF_focal e3 | 0.30 | 0.669 / 0.508 / **0.577** | 0.867 / 0.658 / 0.748 | **0.750** | 0.810 | 0.304 / 0.476 | 0.297 / 0.508 | 57 / 14 of 1,019 (1,227 / 197) | 0.899 / 0.875 |

Arms (published tracer, chain refit on each Hydra's own train1000 maps):

| run | seed thr plain / wide | chain P8 / R8 | chain F1@8 | chain F1@4 | plain F1@8 / F1@4 (plain P8 / R8) | oracle@8 (short) | WIDE cands | vs control (CI95) |
|---|---|---|---|---|---|---|---|---|
| ftC_ctrl_e3 | 0.2 / 0.1 | 0.8723 / 0.7696 | 0.8177 | 0.6060 | 0.8021 / 0.5895 (0.821 / 0.784) | 0.8625 (0.7645) | 6825 | vs published chain -0.0024 [-0.0053, +0.0004] / -0.0032 [-0.0070, +0.0006] |
| ftF_focal_e3 | 0.2 / 0.1 | 0.8763 / 0.7705 | 0.8200 | 0.6087 | 0.8005 / **0.6004** (0.863 / 0.747) | 0.8463 (0.7260) | 5951 | chain +0.0022 [-0.0013, +0.0060] / +0.0028 [-0.0016, +0.0081]; plain -0.0016 / **+0.0110 [+0.0056, +0.0153]**; vs published chain -0.0002 / -0.0005 |
| ftF_focal_e3_eq | 0.1 / 0.065 (equal seed count) | 0.8755 / 0.7659 | 0.8170 | 0.6084 | 0.8035 / 0.5879 (0.820 / 0.788) | 0.8636 (0.7674) | 6984 | chain -0.0007 [-0.0040, +0.0025] / +0.0024 [-0.0021, +0.0077]; plain +0.0014 / -0.0015 [-0.0046, +0.0018] |

Reading: giving the tip loss the FPN changes nothing either. Point F1@4 +0.005 and recall +0.003 over the control;
the fine-tuned Hydra recovers fewer of the published misses at >= 0.1 (14 vs 22) and only 5 more at >= 0.05 with 351
more new seeds. On train1000 the focal model becomes more precise and less complete at 0.2 (P8 0.899, R8 0.875): the
loss mainly recalibrates the map (lower peak values off the strongest tips). The plain +0.011 at 4 px is again the
seed-count artefact (4,461 vs 6,058 seeds at 0.2) and disappears at an equal seed count; the chain is within noise of
the control at both seedings (+0.0022 / -0.0007 at 8 px). The control fine-tune itself costs the chain 0.002-0.003
relative to the published Hydra (the known train1000-gets-cleaner effect; train1000 pos8 0.9385 vs 0.9381 here, so
this time the cause is not visible in the fit set).

## Conclusion (2026-11-25, ~4 h used of the ~8 h budget)
- (a) does not help. A recall-oriented tip head (fixed CenterNet focal loss, sigma 4, stride-4 offsets or 512-px
  output, 2-3x weights on short-arm and crowded tips) changes val tip detection by at most +0.007 F1@4 / +0.008 recall@8
  over its own more-training control, whether trained as a head on the frozen published trunk (T1) or with the FPN
  (T2). Of the 1,019 val tips the published map misses at the tracer's seed threshold, every variant recovers 1-3%
  at the same threshold and 5-8% at a lower one, at ~5% precision for the new seeds. Arm F1 (published tracer +
  stage-1 chain, refit) moves by -0.0041 ... +0.0028 vs the controls, all CIs covering 0; the best new checkpoint
  (ftF_focal_e3) gives 0.8200 / 0.6087 vs the published Hydra's 0.8202 / 0.6092 under the same evaluator.
- Why: the train trunk features are memorised (published tip map: train1000 recall@8 0.917 at thr 0.2, val 0.77-0.79;
  every loss term has a ~2x train-val gap). The val misses (short, crowded, weak-support arms) look like non-tips to
  the features, and the train set offers few such cases to learn from, so no change of target width, loss or weighting
  reaches them. This matches stage2 D_hydra's recall diagnostic (untraced arms have tip probability ~0.01 and
  half-missing support).
- Tracer-input caveat for anyone repeating this: a focal-trained tip map is calibrated lower, so at the tracer's fixed
  thresholds (0.2 plain / 0.1 wide) it seeds ~20-25% fewer arms, which shows up as a large but spurious plain-decode
  gain at 4 px (+0.011, CI clear of 0). Compare at an equal seed count.
- CORE bug: `modified_focal_heatmap_loss` has no positives with the sub-pixel Gaussian targets (F0); fixing it
  (positive = nearest pixel) is a one-line change in `positive = true.eq(1.0)` or in the target rasteriser.
- (b) (the same head in the H9 fused network) was not run: the plan made it conditional on (a) helping.

Disk: `caches/86e052b8`, `caches/c02be6af` (the two fine-tuned Hydras' val + train1000 outputs, 28 GB each,
rebuilt by `eval_seeds.py --hydra` in ~2 min) deleted after the runs; `cache/val_fpn.pt` (4 GB, frozen-trunk val
features, rebuilt by `train_tip.py`) and `hydra_cache/images512` (3.8 GB copy of D_hydra's resized images) kept.
