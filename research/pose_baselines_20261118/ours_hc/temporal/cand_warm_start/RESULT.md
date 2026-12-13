# Candidate `warm_start`: previous-frame curves as warm-start proposals in H9 (2026-11-26)

INTERNAL. Online and causal. No training. H9 is re-run on every frame. Nothing outside this folder was changed.

## Verdict

**Mixed.** The spec as written ("joint" fusion) makes H9 much worse, so it was not chosen. The chosen variant
(`fp_icp_d0.08_k0`, defined below) is a deviation from the spec, and what it really does is score hysteresis.

**The chosen variant's effect on the two regimes**
- **Resting stars:** clearly more stable, at no loss of pseudo F1@8 or F1@4.
- **Righting juveniles (the main target):** almost no help.
  - Missing-seed flicker on flip_i2 falls by only 16%. The expected reduction was 30-60%.
  - The change in flip_i2 |dn| is not significant.

**Accuracy cost**
- Precision drops and recall rises.
- Duplicate copies along long arms increase:
  - pseudo dup/100 goes from 1.29 to 2.04*;
  - dup_blink goes from 0.94 to 1.12*;
  - NMS-duplicate events on sleepy_t04A go from 8 to 32.

## What was implemented

All code is in this folder. The predictor is `ws_predictor.py`, a subclass-style wrapper around the harness's frozen
`DiagPredictor`, with net.py imported read-only. The driver is `run_ws.py`.

**Per frame t, following the spec**
1. **Dense pass:** dense pass, fresh proposals, and the plain H9 head with NMS. This is exactly H9 and gives the provisional curves.
2. **Priors:** frame t-1's emitted arms, at most 24, ranked by score.
   - They are warped source to rigid motion to crop.
   - The motion is `crop` (identity animal motion) or `icp` (`common.icp` from the arms emitted at t-1 to the provisional curves).
   - The warp is exact on the control points.
3. **Prior proposals:** anchor is the spline at 0.5, hv is the anchor logit sampled there, and ptype is 0.
4. **Head re-implementation:** ArmHead.forward is re-implemented with the fresh init plus the prescribed prior control points.
   - All refine stages, sref and score_of run over K' = 64 + |Q|, with cross-attention over both sets.
5. **Score bonus:** `+delta` on priors.
6. **Threshold and NMS:** tau 0.31, then symmetric NMS at 5 px over all K'.
   - Each output arm records its ids, whether it came from a prior or a fresh proposal, and its injection age.
   - A fresh arm that suppressed a prior inherits that prior's id.
7. **Optional `tseed`:** `max(al_t, warp(al_{t-1}) - kappa)` for the anchor and tip maps, warped with the same affine via grid_sample.
   - The fused maps are used only for peak extraction.
   - Seed heat values are read from frame t's own map (deviation 3).

**Safety, per spec**
- **Hard reset:** a crop side change > 25%, an ICP trimmed residual > 6 crop px, or a detection time gap.
- **Ageing out:** a prior survives only if the current image scores it >= tau - delta.

**Self-test** (`selftest.py`)
- **Pseudo-video:** with priors off, the wrapper reproduces cache/h9 on all 5120 pseudo frames (0 count mismatches, max 0.01 px, which is json rounding). Frame 0 of every unit equals H9 in every config.
- **Clips at batch 16:** with the dense pass padded to batch 16 (`--pad 16`), clips match on all but 3 of 2278 frames. All 3 lie in the cache's own last, partial batch of a clip: flip_i2_00836, sleepy_t04A_00597 and sleepy_t04B_00592.

**Batch-size pitfall**
- **What happens:** at batch <= 6, which the first sweep used for clips, H9's bf16 output changes arm counts on 71 of 600 sleepy_t04A frames.
- **Effect on the sweep:** that H9 re-run scores "same" against the cache (0 significant differences). The sweep clip numbers therefore carry a small noise floor.
- **Final numbers:** these use the clips re-run at batch 16 (`runs_pad16/`).

## What failed, and the deviations (all logged in `tuning_log.txt`)

### 1. The spec's joint fusion oscillates
All 18 spec configs fail the guardrail:
- F1@8 drops by 0.029 to 0.042*, F1@4 by 0.023 to 0.027*.
- |dn| rises from 0.53 to 0.98-1.31, and events from 9.0 to 17-25 per 100.
- Clip |dn| rises 3-8x on flip_i2 and sleepy_t04A.

The arm count alternates 16, 10, 16, 11, ... The cause is H9's one-to-one (o2o) score head. When a near-identical prior and fresh copy of an arm are both present, attention splits the score between them.

Idempotence test (frame t's own kept curves fed back into frame t):

| | score |
|---|---|
| plain H9 kept arms | 0.55 |
| prior copy, joint pass | 0.35 |
| fresh copy, joint pass | 0.38 |

Both copies fall near or below tau, so both are dropped. At the next frame there is no prior and they come back. Neither delta nor containment NMS fixes this.

### 2. Priors-only pass ("sep") is dead
Refining and scoring the priors in their own pass, with fresh proposals equal to H9, gives prior scores of 0.01-0.2 and moves their control points by about 8 px. No prior was ever kept, so the output is identical to H9 (16-sequence test).

### 3. Variant used: `fusion='fresh_plain'` (fp)
- **Fresh outputs:** taken from the plain pass, so H9's arms are never perturbed by the priors.
- **Prior outputs:** taken from the joint pass (fresh plus priors, as in the spec).
- **Consequence:** a prior that duplicates a fresh arm is demoted by the o2o head. It survives only where no fresh copy exists (no seed) or where its score plus delta beats a below-threshold fresh twin (hover).

### 4. Other deviations
- **Delta range:** the spec grid {0, 0.02, 0.04} was extended to 0.06, 0.08 and 0.12, because stability improved monotonically with no accuracy loss at 0.04.
- **Extra variants:**
  - ICP reset at 3 and 12 px;
  - containment NMS between prior and fresh proposals (`pfmin`);
  - `geom=fresh_twin`, which emits a fresh twin's curve under the prior's id.
- **tseed heat:** seed heat is read from frame t's map.
- **Predictor location:** the predictor is in this folder, not in `temporal/warm_start/`.
- **Fold A:** the harness has none, so I defined it. The split_group_ids are permuted with `default_rng(20261126)` and the first half is fold A (75 sequences); fold B has 85 (`evalsub.py`).
- **Pseudo sweep metrics:** computed with the harness's own `evaluate.py` functions in `evalsub.py` (identical numbers to `evaluate.py`), with clips scored by `evaluate.py`. The final config was scored by `evaluate.py` alone.

## Tuning and selection (no silent selection)

**Configs tried**
- 18 joint;
- 18 fp;
- 7 fp in round 2: delta 0.06/0.08/0.12 × crop/icp, plus pfmin, ri3 and ri12;
- 3 fp with `geom=fresh_twin` in round 3;
- 9 preliminary 16-sequence tests.

Every row is in `tuning_log.txt` (pseudo all / fold A / fold B with CIs, and the 6 clips).

**Observations**
- tseed (kappa 1 or 2) changes nothing beyond noise in any family.
- crop and icp give similar pseudo results; icp is better on the clips.
- delta is a precision-for-recall knob in this family. Stability improves monotonically, and F1@4 starts to fall at delta >= 0.08 under crop and >= 0.12 under icp.

**Selection rule** (stated after rounds 1-2 had been seen)
1. **Fold-A gate:** fold-A F1@8 and F1@4 differences must not be significantly negative, and their point estimates must be >= -0.0025, which is half the harness LOSS margin.
2. **Target clip:** flip_i2 must not be significantly worse.
3. **Ranking:** maximise the fold-A events/100 reduction.
4. **Veto:** a config that would be flagged LOSS on fold B is rejected. Fold B is used only as this veto.
5. **Ties:** ties within 0.1 events/100 go to the spec defaults.

**Ranking outcome**

| config | fold-A events/100 | outcome |
|---|---|---|
| fp_icp_d0.12_gft | -3.47 | passes the gate (fold-A F1@4 -0.0012); vetoed: fold-B F1@4 -0.0064* |
| fp_crop_d0.08 | -2.97 | vetoed: fold-B F1@4 -0.0057* |
| fp_crop_d0.08_gft | -2.87 | vetoed: fold-B F1@4 -0.0054* |
| fp_icp_d0.08_ri12 | -2.62 | tie with fp_icp_d0.08 (reset 6 = spec default kept) |
| **fp_icp_d0.08** | -2.57 | **chosen** |

The other delta 0.12 variants fail the fold-A gate (fp_crop_d0.12 F1@4 -0.0054, fp_icp_d0.12 -0.0044).

**Chosen config:** `{"motion":"icp","fusion":"fresh_plain","delta":0.08,"kappa":0}` (`fp_icp_d0.08_k0`)
- ICP motion, reset at a side change > 25% or an ICP residual > 6 px.
- 24 priors at most, tau 0.31, NMS 5 px symmetric.

## Final evaluation (harness `evaluate.py`, vs cached raw H9; * = 95% CI excludes 0)

Command (from `harness/`):
```
.venv/bin/python evaluate.py --method warm_start_fp_icp_d0.08_k0 --preds_pseudo ../cand_warm_start/final/preds_pseudo.json --preds_clips ../cand_warm_start/final/preds_clips --out ../cand_warm_start/final/metrics.json
```
Summary line: `ACCURACY ok STABILITY better (9 sig better / 0 sig worse of 14 vs h9)`.

### Pseudo-video, 160 sequences (paired bootstrap over split groups)

| metric | H9 | warm start | diff [95% CI] |
|---|---|---|---|
| F1@8 | 0.8210 | 0.8242 | +0.0032 [+0.0006, +0.0061]* |
| F1@4 | 0.6359 | 0.6345 | -0.0015 [-0.0047, +0.0022] |
| R@8 | 0.7543 | 0.7696 | +0.0153* |
| P@8 | 0.9007 | 0.8871 | -0.0136* |
| \|dn\| | 0.530 | 0.418 | -0.112 [-0.140, -0.085]* (-21%) |
| events/100 | 9.01 | 6.32 | -2.69 [-3.57, -2.05]* (-30%) |
| det-flicker/100 | 5.84 | 4.12 | -1.71* |
| split / merge | 1.72 / 1.76 | 1.30 / 1.26 | -0.42* / -0.50* |
| appear / vanish | 1.96 / 1.97 | 1.41 / 1.39 | -0.55* / -0.58* |
| jump | 1.59 | 0.97 | -0.63* |
| tip-error jitter (px) | 1.67 | 1.58 | -0.10* |
| dup / 100 GT arm-frames | 1.29 | 2.04 | **+0.75*** |
| dup-blink | 0.94 | 1.12 | **+0.17*** |
| FP per frame | 0.83 | 0.98 | |
| linker ID switches / 100 | 0.77 | 0.58 | -0.19* |
| own-ID switches / 100 | n/a | 1.41 | |

Mean track length is 16.9 against 13.7 for H9.

**Results by regime**

| regime | F1@8 | F1@4 | \|dn\| | events/100 | dup-blink |
|---|---|---|---|---|---|
| rest | +0.0003 | -0.0026 | -0.144* (-30%) | -2.96* (-38%) | +0.08 (n.s.) |
| move | +0.0062* | -0.0001 | -0.078* | -2.40* | +0.27* |

**Results by fold**

| fold | F1@8 | F1@4 | \|dn\| | events/100 |
|---|---|---|---|---|
| A | +0.0040 | -0.0003 | -0.110* | -2.57* |
| B | +0.0025 | -0.0024 (n.s.) | -0.113* | -2.79* |

### Real clips (block bootstrap; batch-16 run)

| clip | \|dn\| H9 to WS, diff [CI] | events/100 H9 to WS, diff [CI] | tip residual (source px) |
|---|---|---|---|
| flip_i2 | 0.223 to 0.197, -0.025 [-0.078, 0.000] | 15.88 to 15.09, -0.79 [-2.12, +0.28] | 5.76 to 5.68* |
| sleepy_t04A | 0.553 to 0.406, -0.147 [-0.192, -0.097]* | 6.47 to 4.52, -1.95 [-2.33, -1.54]* | 2.12 to 2.06 |
| flip_i3_R1W1 | 0.270 to 0.270, 0 | 18.53 to 17.18, -1.35 [-2.48, -0.55]* (jumps) | 6.31 to 6.10* |
| flip_i9_R3W1 | 0.327 to 0.264, -0.063 [-0.165, 0.000] | 11.34 to 10.88, -0.46 [-1.14, -0.08]* | 6.11 to 6.10 |
| sleepy_t04B | 0.720 to 0.648, -0.072 [-0.145, +0.002] | 14.19 to 10.41, -3.77 [-4.99, -2.56]* | 5.11 to 4.16* |
| sleepy_t06C | 0.653 to 0.593, -0.060 [-0.118, -0.008]* | 13.67 to 11.54, -2.13 [-3.26, -1.21]* | 5.44 to 5.16* |

Arms per frame on sleepy_t04A go from about 10.5 to 10.9: no arms are dropped. Recall rises on the pseudo-video.

### Prior-derived arms (`final/prior_stats.json`)

**Share of output arms that are prior-derived**

| set | share |
|---|---|
| pseudo rest | 27% |
| pseudo move | 30% |
| sleepy_t04A | 32% |
| sleepy_t04B | 56% |
| sleepy_t06C | 26% |
| flip_i2 | 3% |
| flip_i3 | 13% |
| flip_i9 | 8% |

**Precision on the pseudo-video**

| arms | P@8 | P@4 |
|---|---|---|
| prior-derived | 0.771 | 0.455 |
| fresh, in the same runs | 0.933 | 0.773 |

**Prior P@8 by source family**

| family | P@8 |
|---|---|
| arm_pit | 0.78 |
| sleepy_stars | 0.90 |
| starseg_lab | 0.80 |
| starseg | 0.74 |

**Injection age**
- Median 2 frames.
- 90th percentile 10 frames on the pseudo-video (capped by the 32-frame sequences) and 5 frames on clips.
- Prior P@4 decays slightly with age: 0.49 at age 1, 0.41 at ages 8-15.
- Re-taking the geometry from a fresh twin (`gft`) did not recover F1@4 and raised tip jitter (1.58 to 1.75).

### Event anatomy (diagnose/classify.py rule, unchanged; `final/anatomy.json`, reference `anatomy_h9_ref.json`)

**flip_i2**

| | events | no-seed events (c) | no-seed count flicker | tip-along-arm (d) | score-threshold (a) |
|---|---|---|---|---|---|
| H9 | 166 | 32 | 22.3 | 31 | 12 |
| warm start | 159 | 28 | 18.8 (-16%) | 29 | 14 |

**sleepy_t04A**

| | events | score-threshold (a) | NMS duplicate (b) |
|---|---|---|---|
| H9 | 406 | 367 | 8 |
| warm start | 295 | 249 | 32 |

**Why no-seed events are not rescued on flips**
- **Priors are often absent:** the righting frames are where ICP fails. 11 ICP resets happen on flip_i2, and most no-seed vanish events had no prior in the next frame.
- **Priors that are present land far off:** the warped prior lands 10-70 px from the arm, because the articulation is non-rigid. Its score is then 0.05-0.37 and it is not kept.
- **crop mode does no better:** it has no resets and reaches the same 28 no-seed events.

## Visuals (internal; approved clips only)

The window is the 30 worst raw-H9 seconds, ranked by `events_h9_all.json`.

| clip | window | H9 events in window |
|---|---|---|
| sleepy_t04A | t 220-249 s | 38 |
| flip_i2 | 59 frames | 83 |

Files:
- `viz/sleepy_t04A_final.mp4`, `viz/sleepy_t04A_final_sheet.jpg`
- `viz/flip_i2_final.mp4`, `viz/flip_i2_final_sheet.jpg`

Layout: raw H9 on the left; on the right, the warm start coloured by origin (amber fresh, blue prior-derived). The sleepy sheet shows both the steadier arm count and the parallel duplicate along the long upper arm.

## Cost

**Latency** (`bench.py`; batch 1, eager bf16, 140 frames)

| clip | raw H9 | warm start | added |
|---|---|---|---|
| flip_i2 | 100 ms | 134 ms | +34 ms (about 1.35×) |
| sleepy_t04A | 107 ms | 156 ms | +48 ms |

The machine was heavily shared (load average about 120), so the absolute numbers are inflated.
- **Where the extra time goes:** CPU ICP, a second head pass over 64 + |Q| proposals, NMS over K', and Python bookkeeping.
- **Memory:** 0.7 GB peak at batch 1, and about 2.2 GB allocated (about 4.8 GB reserved) per sweep process at batch 16.
- **GPU time:** about 5 GPU-hours on a shared GPU 0, never above about 10 GB in total for my processes. No training.
- **Disk:** about 5.8 GB in this folder (sweep predictions).

## Harness and diagnosis notes (worked around, nothing edited)

1. **Map size is wrong in the docs.** `harness/README.md`, `api.py` and `cache_models.py` say the cached maps are 64×64 at stride 8, but they are 80×80. H9's maps are 160×160 at stride 3.2 because of the 640-px hybrid trunk.
   - Any candidate that indexes the cached maps with stride 8 samples the wrong place.
   - `diagnose/classify.py: sample_map` assumes stride 4 on the 160-px maps. This affects only the descriptive `support_drop` / `anchor_max` flags, not the primary classes.
2. **Batch-size sensitivity.** Re-running H9 at a batch size other than 16 changes kept arms on about 12% of sleepy frames through bf16 kernel choice. Candidates that re-run the network should run at batch 16 to compare with `cache/h9`.
   - This is itself evidence of how close to the threshold H9's resting-star scores sit.

## Files
- **Code:** `ws_predictor.py`, `run_ws.py`, `evalsub.py`, `eval_clips.sh`, `eval_runs.sh`, `prior_stats.py`, `classify_ws.py`, `render_viz.py`, `bench.py`, `table.py`, `selftest.py`.
- **Final outputs:** `final/` (preds, `metrics.json`, `prior_stats.json`, `anatomy.json`, `meta.json`, `int_*.npz`).
- **Sweep and checks:** `runs/<cfg>/` (sweep), `runs_pad16/<cfg>/` (clips at batch 16), `selftest_runs*/`, `logs/`, `tuning_log.txt`.
