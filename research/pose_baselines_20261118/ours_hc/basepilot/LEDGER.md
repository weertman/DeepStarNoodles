# Base pilot: geometric refinement of annotated arm BASES (ledger, started 2026-11-25 14:00 PST)

Hypothesis: human base placement varies ~5 px because "where the arm meets the disc" is ambiguous; a consistent
geometric definition gives cleaner training targets and better models. Train labels only are refined; val and test
labels are never changed; val is scored with the untouched human labels. No test file opened. GPU0 only
(CUDA_VISIBLE_DEVICES=0), CPUs 48-59. Nothing outside this folder edited (stage-2 code copied to `code/`).

## Code (`code/`)

- copied from `fused/stage2/code` (train / net / losses / data / evalvar / evalrun / predictor ...). Changes:
  `data.py` and `targets.py` read env `BP_LABELS` (refined TRAIN jsonl; val always `data/val.jsonl`, asserted) and
  `BP_CACHE` (dense-target cache dir); refined dense targets = the exact shapes JSON with the arm polylines replaced by
  the refined `arms_raw` (same order; checked 0 count mismatches, 0 outside arms). `launch.sh`: `EPOCHS`, `SEED`,
  `--threads 6`; `evalrun.sh` / `predictor.py` point here.
- `geom.py`: arm-axis centre (least-squares point closest to the inward base tangents), robust Fourier ring r(theta)
  (order 0/1/2 for <4 / 4-7 / >=8 arms, Huber IRLS), arc-shift of each base along its own arm to the ring,
  `ring_ok` guard.
- `refine.py`: writes `labels/train_<method>.jsonl` (`arms_raw` and `arms_gt` = Chaikin x2 + 1-px resample as the export).
- `hydra_maps.py` (published Hydra's support / centreline / base / tip / butthole maps for train and val, uint8),
  `hydra_profile.py` (Hydra base-heat peak and support edge along each arm's own centreline), `consistency.py`,
  `groupstats.py`, `groupcheck.py`, `val_base_decomp.py`, `viz_rings.py`, `viz_refine.py`.

## Definition chosen (step 1)

Bases sit on a small ring: median ring radius 17 px (5-95 %: 10-33 px) in the 512 crops; base spacing ~7-10 px.
Pictures: `figs/rings_train_0.png` (12 random train crops, human bases + fitted ring), `figs/refine_examples.png`
(Hydra base heat, human vs refined bases). The published Hydra's base heat forms a continuous ring through the human
bases in face-on views. A disc-boundary definition from Hydra's support map does not work: support is >= 0.5 already
8 px inward of the human base (median), i.e. the map covers the disc centre region (no edge at the base).
Chosen: **ring** = per crop, robust smooth closed curve fitted to the human bases around the arm-axis centre; each
base slides along its own arm (straight inward extension along the base tangent, or trimming) to the curve. It keeps
the animal's own mean base radius (no global bias vs the val labels) and removes the arm-to-arm scatter along the arm.
v1 (no guard) produced bad curves on edge-on / partial views (figs/refine_examples.png, right column); **ring2** adds
`ring_ok` (largest angular gap <= 150 deg, minor/major sd >= 0.5, sane fitted shape): 2,663 of 4,062 crops refined,
1,390 kept human (844 gap, 410 flat, 136 shape), 27 crops < 4 arms kept.

## Measurements (steps 2-3, train unless noted)

| # | question | result | file |
|---|---|---|---|
| M1 | how far does the human ring scatter within an animal? | radius sd about a circle median 3.3 px, but about the crop's own smooth ring only 0.85 px median abs residual (p90 2.9, p99 7.9); robust sigma 1.3 px | `code/shiftstats.py` |
| M2 | how far does ring2 move bases? (changed crops) | median 0.85 px, mean 1.2, p90 2.7, p99 6.3; 17 % > 2 px, 4 % > 4 px; mean signed shift 0.0 (unbiased) | `results/consistency.json`, `labels/train_ring2_stats.json` |
| M3 | where does the ~6 px model-vs-human base error come from? (VAL, 5 independent methods' consensus, diagnostic only) | along-axis sd 6.9 px = between-crop 4.4 + within-crop 5.3; lateral 4.0 (1.7 + 3.6). Human bases are smooth within a crop (M1), so the within-crop part is mostly model error, not human jitter | `results/val_base_decomp.json` |
| M4 | frame-to-frame consistency of the human ring within a split group (same video) | ring radius / star tip radius varies 23 % (log robust sd) within groups vs 12 % for the tip radius; leave-one-out group norm deviation MAD 4.6-5.0 px | `code/groupstats.py`, `results/group_ring.json` |
| M5 | is that between-frame deviation human noise? Hydra base-peak offset vs (human ring - group norm), VAL (Hydra not fit there) | Spearman -0.23, slope -0.25 (Theil-Sen -0.30): ~30 % of the between-frame ring deviation looks like annotator noise (~2.5 px sd), ~70 % is real or shared; train -0.10 to -0.12 (Hydra fit train) | `results/groupcheck.json` |
| M6 | image check: Hydra base-heat peak along each arm vs the human / ring2 base (changed train crops) | median abs offset 2.48 -> 2.06 px; within-crop MAD 2.90 -> 2.27 px; within 2 px 43.5 -> 46.0 %; mean offset -1.50 -> -1.52 (Hydra inward of both). Hydra was trained on the human train labels, yet agrees better with ring2: the removed scatter is not something Hydra learned from the image | `results/consistency.json`, `results/hydra_profile_train_*.npz` |
| M7 | Hydra fit on train vs val (memorisation of base labels) | base peak median abs offset 2.5 px train vs 5.4 px val; per-crop offset sd 2.8 vs 5.2 | `code/hydra_profile.py` output |
| M8 | DIAGNOSTIC (val labels not modified; an in-memory ring2 copy of val, never used for any reported score): does within-crop human base scatter cost score? Stage-2 A ep80 val preds scored vs human / vs ring2 copy | F1@2/3/4/6/8 0.2667/0.4808/0.6142/0.7515/0.8064 vs 0.2671/0.4822/0.6128/0.7519/0.8055: **no difference** | `code/diag_valring.py`, `results/diag_valring.json` |
| M9 | post-processing: snap PREDICTED bases (A ep80) onto a ring fitted to the crop's predicted starts (alpha 0.5 / 1, guard on / off), human val labels | F1@4 0.6128-0.6142 (none 0.6142), F1@8 0.8064-0.8066: **null** | `code/post_ring.py`, `results/post_ring_A_ep80.json` |
| M10 | A ep80 base-end error on val (matched at 8 px): reference for T1/T2 | base median 6.28 px (within 4 px 29.7 %), along-axis median +0.64 (IQR -3.8 / +5.1); tip median 3.20 | `code/base_err.py`, `results/base_err_A_ep80.json` |

Reading so far: the 5-6 px base error is not within-animal human jitter (humans put an animal's bases on a smooth ring
to ~1 px); it is per-frame ring placement (~30 % of a ~4.6 px between-frame spread looks like annotator noise) and
model error (incl. gross base errors, keypoints/gross_ends.json). Ring smoothing, of labels or of predictions, removes
~1 px and does not move the score (M8, M9).

## Training test (step 4)

| # | run | labels | recipe | val (human labels) | decision |
|---|---|---|---|---|---|
| T0 | `runs/bp_ring_v1_aborted` | ring v1 (no guard) | stage-2 A recipe, 80 ep | aborted at step 150: 4.9 s/step on the shared GPU0 (80 ep = 27 h); v1 also bent bases in edge-on views | replaced by T1/T2 |
| T1 | `runs/bp_ring2_e20` | ring2 | stage-2 A recipe (`--aug strong`, seed 20261120), **20 epochs** (5,060 steps, 2.8 h; 1.7-3.2 s/step on the shared GPU0) | monitor ep10/20 0.758 / 0.767 @8. evalvar best@8 NMS6 tau 0.21 0.7920 / 0.5837; **harness (sum-chosen NMS5 tau 0.24) F1@8 0.7921 (P 0.870 R 0.727), F1@4 0.5983**, @2/6 0.253 / 0.733, Chamfer median 2.65, group-macro 0.709. Base end (matched @8): median 6.23 px, within 4 px 29.6 %, along-axis median +0.37 | see T2 |
| T2 | `runs/bp_ctrl_e20` | human (control) | same, 20 epochs (started 1 h later, ran alongside T1) | monitor 0.757 / 0.771. evalvar best@8 NMS6 tau 0.21 0.7951 / 0.5868; **harness (NMS5 tau 0.25) F1@8 0.7912 (P 0.887 R 0.714), F1@4 0.6008**, @2/6 0.251 / 0.732, Chamfer 2.65, group-macro 0.709. Base end median 6.26 px, within 4 px 30.0 %, along +0.46 | **T1 - T2 over the 24-point NMS x tau grid: @8 -0.0015 (range -0.005..+0.003), @4 -0.0013 (-0.004..+0.003): null**; base-end error unchanged (6.23 vs 6.26 px) |
| T3 | `runs/bp_ring2_e20_s2` | ring2 | as T1, seed 20261121 | monitor 0.760 / 0.767. evalvar best@8 NMS6 tau 0.23 0.7924 / 0.5930; **harness (NMS6 tau 0.24) F1@8 0.7899 (P 0.875 R 0.720), F1@4 0.5942**, @2/6 0.249 / 0.731, group-macro 0.710. Base end median 6.22 px, within 4 px 29.1 % | see T4 |
| T4 | `runs/bp_ctrl_e20_s2` | human | as T2, seed 20261121 | monitor 0.764 / 0.768. evalvar best@8 NMS6 tau 0.21 0.7966 / 0.5891; **harness (NMS5 tau 0.24) F1@8 0.7936 (P 0.871 R 0.729), F1@4 0.6012**, @2/6 0.243 / 0.735, group-macro 0.716. Base end median 6.37 px, within 4 px 28.5 % | **T3 - T4 grid: @8 -0.0038 (-0.007..-0.001), @4 -0.0032 (-0.007..+0.006)** |

Paired summary (`results/paired_summary.json`; grid = the 24 NMS 5/6 x tau 0.19-0.35 evalvar points, same for both runs):

| seed | ring2 - control @8 (grid mean) | @4 | harness ring2 / control (F1@8, F1@4) | base-end median px |
|---|---|---|---|---|
| 20261120 | -0.0015 | -0.0013 | 0.7921 / 0.5983 vs 0.7912 / 0.6008 | 6.23 vs 6.26 |
| 20261121 | -0.0038 | -0.0032 | 0.7899 / 0.5942 vs 0.7936 / 0.6012 | 6.22 vs 6.37 |
| mean | **-0.0027** | **-0.0023** | 0.7910 / 0.5962 vs 0.7924 / 0.6010 | 6.23 vs 6.32 |

Seed-to-seed spread of the same labels (grid mean): control 0.002 @8 / 0.004 @4, ring2 0.000 / 0.003. The ring2 effect is
the same size as the seed spread and negative in both seeds; base-end error moves -0.1 px (within noise). The 20-epoch
runs sit ~0.01 below the 80-epoch stage-2 A (0.8064 / 0.6142), as expected for the shorter schedule; the comparison is
paired at equal length.

## Conclusion and recommendation

**Do not adopt geometric base refinement.** The premise does not hold for these labels: annotators place one animal's
bases on a smooth ring to ~1 px (M1), so a consistent geometric definition has little to remove (median move 0.85 px,
M2). The ~6 px base-end error of every model is model error plus per-frame ring placement (M3-M5); only ~30 % of the
frame-to-frame ring spread looks like annotator noise (~2.5 px). Removing the within-animal scatter does not change the
score of an existing model (M8), snapping predicted bases to a ring does nothing (M9), and training on ring2 labels is
-0.003 / -0.002 (F1@8 / F1@4) vs the paired control over two seeds, i.e. null to slightly negative. The image check (M6)
says ring2 is slightly closer to Hydra's base heat (2.48 -> 2.06 px), but this does not carry into the score. A
group-shrink variant (ring radius pulled 30 % towards the split group's norm; `code/groupshrink.py`,
`labels/train_groupshrink_offsets.json`) was screened only by the val diagnostic: scoring A against a ring2 +
group-shrink val copy changes F1@4 by -0.0002 (0.6142 -> 0.6140), so it was not trained. If base ends matter,
the stronger path is the model side: the keypoints track's gross base errors (wrong continuation at the disc, lateral
jumps) and Hydra-map distillation (stage-2 E/F raised base recall6 0.777 -> 0.829), not the labels.

## Files and cleanup

`labels/train_ring2.jsonl` (+ `_stats.json`) is the refined TRAIN label file (val/test untouched).
`runs/<run>/`: `train.log`, `monitor.json`, `ep020.pt`, `ep020_{evalvar,choice,config,preds,score,tols,base_err}.json`.
`results/`: `consistency.json`, `val_base_decomp.json`, `group_ring.json`, `groupcheck.json`, `diag_valring.json`,
`post_ring_A_ep80.json`, `base_err_A_ep80.json`, `paired_summary.json`, `hydra_profile_*.npz`. `figs/`: `rings_train_0.png`,
`refine_examples.png`, `consistency.png` (train crops, internal). `results.jsonl`: one row per analysis / run.
Deleted at the end: `cache_control/`, `cache_ring2/` (dense targets, 11 GB each; rebuild with
`BP_CACHE=.. [BP_LABELS=..] code/targets.py --split train`, ~3 min), `hydra_maps/` (5.6 GB; `code/hydra_maps.py train|val`),
`ep010.pt` / `last.pt`, ring v1 labels. Nothing left running. GPU0 only (shared with ocean-mind and the tip-head
track; one run at a time until memory allowed two), CPUs 48-59. No test file opened.
Wall time: 14:00-20:40 2026-11-25 (~6.7 h).
