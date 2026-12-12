# Lens "shape": curve shape and tight-tolerance localisation (2026-11-20)

All selection on **val** (478 crops). The learned filter is fitted on **train1000** only. Nothing under
`test_locked/` or any test file was opened. Frozen Hydra and tracer were not retrained; `hc.py`, caches,
`core_snapshot` and `MODELS` were not modified.

Targets (val): YOLO26s-pose base F1@8 0.7993 (P 0.855 R 0.751), F1@4 0.596. Ours base 0.8015 / 0.5853.

## Result

**Shape (the lens itself): no geometric change helps.** Every way of re-shaping or re-localising the finished
polylines lands within ±0.002 F1 of the published geometry at 2–8 px, or is worse (E01–E05, E08, E15).

**What does help is an arm-quality filter** that works from shape and localisation features (E06–E15). It is
a gradient-boosted classifier fitted on train1000 and run after the tracer.

| setting | P@8 | R@8 | F1@8 | F1@4 | F1@2 / @3 / @6 | extra ms/crop |
|---|---|---|---|---|---|---|
| ours base (published) | 0.8200 | 0.7838 | 0.8015 | 0.5853 | 0.2364 / 0.4496 / 0.7291 | – |
| **ours + fast filter (tau 0.4613)** | 0.8724 | 0.7505 | **0.8069** | **0.6022** | 0.2461 / 0.4656 / 0.7397 | **2.9** (GPU path, measured in situ) |
| YOLO26s-pose base | 0.855 | 0.751 | 0.7993 | 0.5964 | – | – |

Paired bootstrap over 180 val `split_group_id` groups (2,000 draws), from `bootstrap_val.json`:

| comparison | ΔF1 [95% CI] |
|---|---|
| filtered − YOLO base, 8 px | +0.0076 [−0.0038, +0.0181] |
| filtered − YOLO base, 4 px | +0.0058 [−0.0133, +0.0231] |
| filtered − ours base, 8 px | +0.0054 [0.0000, +0.0098] |
| filtered − ours base, 4 px | +0.0169 [+0.0127, +0.0203] |

Ours now leads YOLO at both tolerances, but on val alone neither lead is statistically clear.

## How to apply

```python
import sys; sys.path.insert(0, ".../ours_hc/lenses/shape")
from fastfilter import ArmFilter
filt = ArmFilter.load()                                   # filter_fast.pkl = {clf: HGB fitted on train1000, tau: 0.4613}
arms = trace_arms_noodle_batch(raw, x, tracer, params)    # unchanged published tracer and params
arms = filt.filter_batch(arms, raw)                       # raw = the (B,18,H,W) Hydra logits batch, CUDA or CPU
```

- `apply_val.py` runs this end to end from the val cache. It reproduces F1@8 0.8069 and F1@4 0.6022 (`apply_val.json`).
- There are no tracer parameter overrides, and the geometry is left as published.
- Cost: 2.9 ms/crop in situ. That covers grid_sample of 6 channels on the GPU, CPU features and HGB predict, in batches of 16.
- CPU-only benchmark (`bench_filter.py`): features 2.4 ms/crop and predict 0.14 ms/crop.
- HGB predict must run single-threaded. `ArmFilter` does this with threadpoolctl. With 8 OpenMP threads on the loaded machine, predict took 13 ms/crop.

## Diagnostics (why shape does not help)

- **Smoothing is not the cause of flatness.** Walker steps are 5.94 px (median 5.96), so the published box window of 5 spans about 24 px. Removing smoothing (window 1) or using Savitzky–Golay changes F1@4 by +0.0015 at most (E04, E05).
- **Failing pairs are offset along their whole length.** Of the 3,763 pairs matched at 8 px, 27% have a cost of 4–8 px. The cost comes from lateral offset or overshoot along the whole arm, not from extent: the extent-only cost of these pairs is 0.35 px (median), and the GT→pred error is about 5 px in every arc decile.
- **The Hydra centreline ridge is further from GT than our trace.** On matched arms, mid-arm |ridge − GT| is 3.05 px and |ours − GT| is 2.86 px. Snapping to the ridge worsens even well-matched arms: pairs with cost below 2 px get +0.18 px, and F1@4 drops by 0.017 (E01). With a dead zone (move only the part of the offset beyond 1–2 px), the result is neutral (E08).
- **The inward offset is shared by all methods.** Measured toward the centre of curvature, the offset grows with GT curvature in the same way for ours, YOLO and KRCNN: +0.25 px at κ < 0.005/px, rising to +3.6 px at κ > 0.04/px. Mean |offset| is 2.85 for ours, 2.79 for YOLO and 2.77 for KRCNN. Unsharp-mask "de-flattening" does not help (E02).
- **There is no systematic translation between predictions and GT.** The mean pred − GT displacement is (−0.25, −0.11) px, and a global shift of ±0.5–1 px gives ≤ +0.002 (q8 diagnostic).
- **Changing the ends does not help.** Fixed base extension or tip trimming gives ≤ +0.0008 at 8 px and loses at 4 px (E03). An oracle (GT-aware) trim of overshoot at both ends would give only +0.02 at 4 px.
- **The 4-px gap to YOLO is a precision gap, not a localisation gap.** On val, ours has more true positives at 4 px than YOLO (about 2,749 vs 2,689). On arms matched by both at 8 px, a similar share of each method's arms lies within 4 px (0.770 vs 0.778), and the per-arm costs correlate (r 0.63). Ours has 4,589 predictions against YOLO's 4,217, so ours loses at 4 px on precision. Removing likely false positives therefore raises F1 at every tolerance.

## Filter features (`fastfilter.NAMES`, 45)

- **Tracer scalars:** tip and base score, has_base, state confidence, step cost, length, length relative to the crop median, steps, stop reason.
- **Geometry:** straightness, mean and max turn, radial distance of base and tip from the centroid of the crop's arms.
- **Hydra maps sampled along the 4-px polyline:** support and centreline (mean, min, p10, fraction above threshold, values at the ends), agreement of direction dx/dy with the tangent, tip heat at the tip end, base heat at the base end.
- **Overlap with the other arms of the crop:** one-sided mean distance to the nearest arm, the reverse distance, symmetric distance, length ratio, identity distance, whether the nearest arm is longer, number of longer and total arms within 4 px, distance to the nearest longer arm.

Feature-set ablation at about 8% drop (E10, F1@8 / F1@4):

| features | F1@8 | F1@4 |
|---|---|---|
| tracer scalars only | 0.799 | 0.594 |
| + geometry | 0.801 | 0.596 |
| + maps | 0.803 | 0.598 |
| + overlap | 0.810 | 0.600 |

The overlap features (duplicates and fragments) and the map-support features matter most. Embedding-consistency and mouth features (E09) add nothing.

The train1000 arms are 95.4% true positives at 8 px, against 82.0% on val, because the frozen models fit train well. The probabilities are therefore not calibrated for val, and tau was chosen on val as a quantile (drop the lowest 10%).

## Experiment ledger

`results.jsonl` has every scored configuration: 126 rows, each with P/R/F1 at 2, 3, 4, 5, 6 and 8 px. The ms values in the E01–E05 rows include unoptimised map loading and pure-Python loops, so they are not deployable costs. All of those geometry changes were rejected anyway.

| exp | idea / change | best val P/R/F1@8 | best val P/R/F1@4 | ms/crop | decision |
|---|---|---|---|---|---|
| E00 | published polyline (cache repro) | 0.8200/0.7838/0.8015 | 0.5988/0.5724/0.5853 | – | baseline |
| E01 | snap every point perpendicular to the tangent onto the centreline local max (parabolic sub-pixel), centreline centroid, or support midline; offsets smoothed and clipped | sup_mid R5: 0.8202/0.7840/0.8017 | sup_mid: 0.5993/0.5728/0.5857 (cl_peak 0.5685) | 13–49 (unopt.) | reject: ridge is further from GT than the trace |
| E02 | unsharp-mask de-flattening p + λ(p − G_σ p), σ 4–16 px, λ 0.5–2 | 0.8202/0.7840/0.8017 | 0.6003/0.5738/0.5868 | ~14 | reject (noise level) |
| E03 | fixed base extension / tip trim along the tangent | 0.8209/0.7846/0.8023 (tip −2) | 0.5990/0.5726/0.5855 | ~20 | reject |
| E04 | re-smooth raw walker path: smooth_window 1/3/5/7, spacing 2/4 | 0.8202/0.7840/0.8017 | w1: 0.6003/0.5738/0.5868 | ~9 | reject (+0.0015 @4 at most) |
| E05 | Savitzky–Golay (5,2), (7,3), (9,3) on raw walker path | 0.8196/0.7834/0.8011 | 0.6003/0.5738/0.5868 | ~20 | reject |
| E06 | HGB arm filter (43 features, target matched@8), train1000 fit, drop p < tau | 0.8553/0.7684/0.8095 | 0.6487/0.5580/0.5999 (12% drop) | 25 (unopt.) | promising |
| E07 | filter variants: logistic regression / target matched@4 / small HGB / no overlap features | y4 8%: 0.8640/0.7596/0.8085 | y4 10%: 0.6516/0.5605/0.6026 | – | target y4 best; overlap features needed |
| E08 | centreline snap with a dead zone (1–2 px), R 8, clip 8 | 0.8200/0.7838/0.8015 | 0.6010/0.5745/0.5874 | – | reject |
| E09 | + embedding-consistency, endpoint heat, mouth features | 0.8650/0.7605/0.8094 | 0.6634/0.5580/0.6062 | +9 | no gain over E07 |
| E10 | feature-set ablation S1–S3 | S3: 0.8652/0.7607/0.8096 | S3: 0.6622/0.5570/0.6050 | – | keep S3 (maps + overlap) |
| E11 | **fast filter** (vectorised features, 4-px points, 45 features), HGB target y4 | 0.8724/0.7505/**0.8069** (tau 0.4613) | 0.6511/0.5601/**0.6022** | **2.9** | **chosen** |
| E12 | + rule de-dup (drop arm whose one-sided distance to a longer arm < d) | d5+4%: 0.8663/0.7582/0.8086 | d5+8%: 0.6623/0.5555/0.6042 | +0 | same frontier, extra rule; not adopted |
| E13 | grid d × drop quantile, objective = min margin over YOLO | d6 q.07: 0.8863/0.7405/0.8069 | 0.6629/0.5538/0.6035 | – | min margin +0.0075 vs +0.0062 for the chosen setting; not worth the extra rule |
| E14 | mean of p_y4 and p_y8; bigger HGB | 0.8743/0.7521/0.8086 | 0.6496/0.5588/0.6008 | – | same frontier |
| E15 | chosen filter + smooth_window 1 / tip −2 | 0.8726/0.7507/0.8071 | 0.6521/0.5609/0.6031 | – | noise level; keep published geometry |

The trade-off curve is flat. Dropping 5–12% of arms moves along it: F1@8 0.809→0.803 while F1@4 rises 0.596→0.607 (E11, E13). Recall falls from 0.784 to 0.75, so the filter gives up part of ours' recall advantage.

## Files

| file | role |
|---|---|
| `capture.py` | trace a split once and keep each arm's raw walker path (wraps `_smooth_resample`); `arms_{val,train1000}.pkl` |
| `mkmaps.py` | float16 activated support/centreline/dx/dy cache, in the scratchpad (used by `run.py` for E01–E08) |
| `common.py`, `run.py` | scoring (`hc.score` at 2/3/4/5/6/8 px), matched-pair helpers, experiment runner that writes `results.jsonl` |
| `refine.py` | ridge snapping, support midline, dead zone, unsharp de-flattening, end adjustment (all rejected) |
| `features.py`, `build_ds.py`, `build_ds2.py`, `fit_filter.py`, `exp*.py` | E06–E15 |
| `fastfilter.py` | **deployable filter** (`ArmFilter`, CPU or GPU sampling) |
| `build_fast.py` | features for the fast filter |
| `filter_fast.pkl` | fitted HGB + tau |
| `clf_fast_y4.pkl`, `clf_fast_y8.pkl` | the classifiers fitted in E11 |
| `apply_val.py`, `apply_val.json` | end-to-end reproduction and in-situ timing |
| `bench_filter.py` | CPU timing |
| `bootstrap.py`, `bootstrap_val.json` | paired group bootstrap |
| `viz/bad_pairs_4to8.png`, `viz/ours_bad_yolo_good.png` | inspected failure cases |
