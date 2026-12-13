# Bases lens ledger (2026-11-20, 11:28-13:05 PST)

All numbers are on val (478 crops); val was used only for selection. Everything fitted was fitted on train1000.
Reference numbers: ours F1@8 0.8015 (P 0.820 R 0.784), F1@4 0.5853. YOLO26s-pose F1@8 0.799, F1@4 0.596.
Geometry is measured on 8-px matched pairs. base_dist = |pred base - GT base| (px); len = mean pred/GT arc length.
Every scored row is also in results.jsonl, which carries the f1_2, base_off, reach and n_pred columns too.

## Result

**EndFix** (`endfix.py` + `endfix_models.pkl`, fitted by `fit_endfix.py`) is a learned end-point corrector
that runs after the tracer:
F1@8 **0.8043** (P 0.8228 R 0.7865), F1@4 **0.5904** (P 0.6041 R 0.5774), F1@2 0.2464.
Paired group bootstrap over split_group_id (2000 draws, `boot.py`):
- F1@4: +0.0051 [+0.0010, +0.0091]
- F1@8: +0.0028 [+0.0006, +0.0051]
- P(delta <= 0) = 0.009 for both.

Cost: 3.2 ms/crop on CPU when applied per 16-crop batch (`EndFix.batch`, single-threaded GBR predict), measured
on a loaded 64-core box. Per-crop `__call__` costs 4.6-7 ms. **Gotcha:** an OpenMP-threaded HistGB predict on
these tiny arrays took 760 ms/crop under load, so endfix pins predict to one thread (threadpoolctl).
EndFix beats YOLO at 8 px but **not at 4 px** (0.5904 vs 0.596).

## Diagnosis (why bases are not the lever we hoped)

- D1. Along the GT arm, pred-base minus GT-base has median +2.2 px and mean +1.4 px. But the spread is huge:
  IQR -4.6..+7.1 px, and 25% of bases are more than 4.6 px *proximal*. The bias is small and the variance is large.
- D2. Using the centroid of the predicted bases as the disc centre, the per-crop radial bias (pred - GT) is
  +0.3 px mean. Within a crop, the GT base radius has std 5.3 px; ours has 2.8 px. Annotators click the base
  inconsistently, and ours is the steadier of the two.
- D3. The base map does not know better than the tracer. Peaks of the base map are no closer to the GT base:
  snapping to the nearest peak made base_dist worse at every radius (3-12 px). Base heat at the GT base has
  median 0.32; at our base it is 0.42.
- D4. GT-free 1-D estimators along the arm axis all leave the mean along-axis error between 6.6 and 6.9 px:
  - zero shift: 6.91 px
  - best constant (-2 px): 6.73 px
  - base-map argmax / centroid in a window: 6.63 px
  - support/centreline extent: 9-11 px (worse)
- D5. The tracer always takes 6-px steps, so its base is quantised at 6 px. P(base) has median 0.78 at the
  stop step and 0.24 one step earlier. The policy's discarded final displacement, used to extend, gives
  6.75 px at alpha 0.5. stop_reason is 'base' for 4585/4589 arms, so max_steps is irrelevant.
- D6. Oracles on the matched arms (upper bounds):
  - perfect along-axis base: F1@4 0.6038 (+0.019)
  - exact GT base point: 0.6292 (+0.044)
  - perfect along-axis tip: 0.6013
  - both ends along-axis: 0.6215

  So ends matter at 4 px, but the fields carry little of that information.
- D7. Chamfer cost is spread over the whole arm. In pairs with 4 < cost <= 8, each decile contributes 0.22-0.40.
  The per-arm *mean signed lateral offset* mid-arm is |2.38| px on val, against a within-arm sd of 1.27 px.
  On train1000 it is only |1.31| px, because Hydra fits its training crops. This per-arm shift dominates the
  4-px misses, and it cannot be learned from train1000. Pulling points onto the centreline ridge makes it worse
  (E clsnap): the trace already sits on the predicted ridge, and the GT is off that ridge.
- D8. There is a global (dx, dy) offset GT - pred of (+0.21, +0.15) px on val, and +0.54 px in x for
  starseg_lab. It is (+0.02, +0.05) on train1000, so it cannot be applied legitimately.
- D9. Missed short arms (<45 px GT, recall 0.30-0.56) are absent, not near-misses: the closest prediction is
  at median Chamfer 20.8 px. This is a seed/recall issue, not a base issue.
- D10. The training targets come from train crops on which Hydra is overfit. The sd of the GT-minus-pred base
  offset is 4.7 px on train vs 9.4 px on val, and for the tip 5.1 vs 7.8 px. Any corrector learned on
  train1000 therefore sees a cleaner problem than val. Its val gains are real but small: correlation ~0.2
  with the val targets.

## Experiments

| # | idea | change | P8 | R8 | F1@8 | P4 | R4 | F1@4 | ms/crop | decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline reproduce | trace_save.py val base | 0.8200 | 0.7838 | 0.8015 | 0.5988 | 0.5724 | 0.5853 | 0 | reference |
| 1 | constant base extension | extend straight 2 px | 0.8204 | 0.7842 | 0.8019 | 0.5999 | 0.5734 | 0.5864 | <0.1 | noise-level |
| 2 | " | 3 px | 0.8200 | 0.7838 | 0.8015 | 0.5960 | 0.5697 | 0.5825 | <0.1 | reject |
| 3 | " | 4 px | 0.8204 | 0.7842 | 0.8019 | 0.5956 | 0.5693 | 0.5821 | <0.1 | reject |
| 4 | " | trim 2 px | 0.8198 | 0.7836 | 0.8013 | 0.5977 | 0.5713 | 0.5842 | <0.1 | reject |
| 5 | snap base to base-map peak | nearest peak within R=3..12 (geometry only, D3) | - | - | - | - | - | - | - | base_dist worse; reject |
| 6 | tracer: stop later | modified rollout: terminate at base only if P(base)>=0.6 | 0.8196 | 0.7834 | 0.8011 | 0.5990 | 0.5726 | 0.5855 | 0 | reject |
| 7 | " | P(base)>=0.7 | 0.8184 | 0.7819 | 0.7997 | 0.5982 | 0.5715 | 0.5846 | 0 | reject |
| 8 | tracer: stop earlier | base_state_threshold 0.4 | 0.8188 | 0.7832 | 0.8006 | 0.5969 | 0.5709 | 0.5836 | 0 | reject |
| 9 | base_score / dedup order | base_hit_radius 3 | 0.8204 | 0.7840 | 0.8018 | 0.5998 | 0.5732 | 0.5862 | 0 | noise |
| 10 | " | base_threshold 0.1, base_hit_radius 10 | 0.8200 | 0.7840 | 0.8016 | 0.5991 | 0.5728 | 0.5857 | 0 | noise |
| 11 | smoothing (length on curves) | re-smooth raw path, window 1, spacing 4 | 0.8196 | 0.7834 | 0.8011 | 0.6003 | 0.5738 | 0.5868 | 0 | noise |
| 12 | " | window 3, spacing 4 | 0.8196 | 0.7834 | 0.8011 | 0.5995 | 0.5730 | 0.5859 | 0 | noise |
| 13 | " | window 5, spacing 2 | 0.8202 | 0.7840 | 0.8017 | 0.5995 | 0.5730 | 0.5859 | 0 | noise |
| 14 | tip seed subpixel | quadratic refinement of the tip end on the tip map | 0.8196 | 0.7834 | 0.8011 | 0.5990 | 0.5726 | 0.5855 | <0.5 | reject |
| 15 | centreline snap (out of lens) | shift points along the normal to the ridge centroid (p2) | 0.8189 | 0.7828 | 0.8004 | 0.5964 | 0.5701 | 0.5830 | ~2 | reject |
| 16 | " | p4 / p4+smooth3 / p8 / alpha 0.5 | <=0.8196 | | 0.7989-0.8011 | | | 0.5796-0.5840 | ~2 | reject |
| 17 | learned base corrector | GBR (abs loss) on 15x9 local grid of 10 logit maps + 12 scalars -> s along the arm | 0.8209 | 0.7846 | 0.8023 | 0.5993 | 0.5728 | 0.5857 | ~4 | small |
| 18 | learned tip corrector | same at the tip end, s only | 0.8207 | 0.7844 | 0.8021 | 0.6008 | 0.5743 | 0.5872 | ~4 | small |
| 19 | " | tip s + lateral n | 0.8209 | 0.7846 | 0.8023 | 0.6008 | 0.5743 | 0.5872 | ~4 | |
| 20 | both ends | s only | 0.8211 | 0.7848 | 0.8026 | 0.6008 | 0.5743 | 0.5872 | ~7 | |
| 21 | both ends | s + n (blend 12 px) | 0.8213 | 0.7850 | 0.8028 | 0.6023 | 0.5757 | 0.5887 | ~7 | keep |
| 22 | " | x0.7 shrink | 0.8207 | 0.7844 | 0.8021 | 0.6006 | 0.5740 | 0.5870 | | reject |
| 23 | " | lateral blend 6 px | 0.8213 | 0.7850 | 0.8028 | 0.6010 | 0.5745 | 0.5874 | | reject |
| 24 | " | lateral blend 20 px | 0.8217 | 0.7855 | 0.8032 | 0.6032 | 0.5765 | 0.5896 | | keep |
| 25 | " | squared loss, blend 12 | 0.8226 | 0.7863 | 0.8040 | 0.6045 | 0.5778 | 0.5908 | | keep |
| 26 | " | **squared loss, blend 20 (FINAL)** | 0.8228 | 0.7865 | **0.8043** | 0.6041 | 0.5774 | **0.5904** | 3.2 (batch16) | **best** |
| 27 | " | sq, blend 30 | 0.8228 | 0.7865 | 0.8043 | 0.6032 | 0.5765 | 0.5896 | | same |
| 28 | " | sq, blend 50 | 0.8215 | 0.7853 | 0.8030 | 0.6023 | 0.5757 | 0.5887 | | reject |
| 29 | " | sq, grid every 2nd sample | 0.8231 | 0.7867 | 0.8045 | 0.6010 | 0.5745 | 0.5874 | | worse at 4 px |
| 30 | " | sq, 6 channels (support, centre, dx, dy, base, tip) | 0.8220 | 0.7857 | 0.8034 | 0.6047 | 0.5780 | 0.5911 | | equivalent; cheaper alternative |
| 31 | " | sq, min_samples_leaf 200 | 0.8228 | 0.7865 | 0.8043 | 0.6036 | 0.5770 | 0.5900 | | same |
| 32 | " | sq, targets clipped at 10 | 0.8211 | 0.7848 | 0.8026 | 0.6032 | 0.5765 | 0.5896 | | reject |
| 33 | " | sq, x1.3 | 0.8228 | 0.7865 | 0.8043 | 0.6038 | 0.5772 | 0.5902 | | same |
| 34 | " | sq, s only (no lateral) | 0.8213 | 0.7850 | 0.8028 | 0.6010 | 0.5745 | 0.5874 | | lateral matters at 4 px |
| 35 | " | sq, 400 iter (early stopping -> identical) | 0.8228 | 0.7865 | 0.8043 | 0.6041 | 0.5774 | 0.5904 | | same |
| 36 | final re-fit + apply to hc.trace output | eval_endfix.py / time_batch.py | 0.8228 | 0.7865 | 0.8043 | 0.6041 | 0.5774 | 0.5904 | 3.2 CPU batched; 4.6-7 per crop | reproduces; bootstrap CI > 0 |

Experiments 17-35 use 4 HistGradientBoostingRegressors (base s, base n, tip s, tip n). Each is fitted on
train1000 matched pairs: 10,859 arms, 1,362 features.

## How to apply

```python
import sys; sys.path.insert(0, ".../ours_hc/lenses/bases"); import endfix
fix = endfix.EndFix.load()                      # endfix_models.pkl, blend=20
arms_batch = trace_arms_noodle_batch(raw, x, tracer, params)      # unchanged tracer, default params
arms_batch = fix.batch([raw[i, :10] for i in range(len(raw))], arms_batch)   # or fix(raw_i, arms_i) per crop
```

Apply it last: after the tracer's built-in suppression and after any other arm-set filter, because it only
moves polyline end points. It does not change the arm set, scores or identities.

To rebuild, run in this folder:
1. `trace_save.py train1000 base` (the published tracer on train1000)
2. `fit_basefix.py base` and `fit_basefix.py tip` (training features and targets)
3. `fit_endfix.py`

`basefix.py` is the reference (slow) feature code; `endfix.features` matches it to within 5e-5.
