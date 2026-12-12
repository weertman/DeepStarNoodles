# VERIFY: smooth_gap (adversarial check, 2026-11-26)

Verifier work folder: `ours_hc/temporal/verify_smooth_gap/` (scripts, logs, json, renders). Only this file was written in `cand_smooth_gap/`.
Every script ran on CPU. It called `cand.prep(..., use_cache=False)`, so nothing was written into the candidate's cache.

## Verdict

**The numbers reproduce, but the chosen configurations misplace arms whenever the animal moves fast.**

- **The picks.** The picks are `smooth_gap_rts_W3_G2` and `smooth_rts_W3`. Both compose *smoothed* ICP increments (`xform=smooth_inc`, deviation 4 from the spec).
  - On the real righting stretch of flip_i2, they move observed arms off the animal and into open water, up to 81-91 crop px away.
  - On the pseudo-video, F1@4 falls significantly once the motion per step is 2-3x the harness move regime.
  - The harness pseudo move regime is a slow, smooth random walk (about 1 deg per frame), which fits that smoother's own assumption. So the selection protocol could not see this failure.
- **Use at rest only.** smooth_inc is acceptable only for resting footage. There, all three sleepy clips gain a lot and the arms look right.
- **Use with motion.** For general or moving footage, use the spec-faithful raw-ICP smoother, `smooth_rts_specICP`.
  - It displaced no arms on flip_i2, and its F1@4 is flat at every motion stride.
  - It removes about half as much jitter (pseudo tip jitter -0.39 px instead of -0.80).
- **Gap filling (G = 2).** It halves count flicker at rest, and the fills look right on sleepy_t04A. On flip_i2, though, it adds thin filled arms in open water during the righting. Their precision is 59% at 8 px and 31% at 4 px.

## 1. Re-run

**Harness re-run.** I ran the harness `evaluate.py`, unchanged, with `--ref h9` on the saved predictions of `smooth_gap_rts_W3_G2`, `smooth_rts_W3` and `smooth_oneeuro_causal` (`re_*.json`, `logs/re_*.log`). The summary lines are identical to RESULT.md:

- smooth_gap_rts_W3_G2:
  - pseudo F1@8 0.8253, F1@4 0.6361, |dn| 0.265, ev/100 4.20, tipjit 0.94.
  - clips: flip_i2 |dn| 0.261 / ev 14.97; sleepy_t04A |dn| 0.272 / ev 2.92.
  - Verdict: ACCURACY ok, 9 significantly better / 0 significantly worse.
- smooth_rts_W3: F1@8 0.8208, F1@4 0.6361, tipjit 0.87.
- One Euro: F1@8 0.8205, F1@4 0.6352, tipjit 1.28.

**Regeneration from `cand.py`.** I regenerated the outputs from the code with no prep cache (`verify_lag.py`, `score_lag.py`):

- **Scope:** the pseudo move sequences, plus flip_i2 and sleepy_t04A.
- **Configurations:** all four finals.
- **Result:** 0 arm-count mismatches against the saved predictions, and a maximum coordinate difference of 0.005 px (rounding). The saved files come from the code as described.

## 2. Degenerate stability, leakage and tuning

**Arms are never dropped.** Per frame, the method count minus the H9 count is never below 0 on flip_i2 or sleepy_t04A for any configuration. The smoothers keep the count exactly. G2 only adds arms: up to +4 on flip_i2 (frame 130: H9 6, G2 10 on a 7-armed animal) and up to +2 on sleepy. An arm that comes into view therefore appears at the same frame as in H9. Being offline, the RTS window uses future frames, so a new arm's first frame is not held back.

**No test data and no GT leakage.**
- No file under `test_locked` and neither banned clip is referenced.
- `cand.py` reads no labels.
- GT is read only by the fold-A selection scoring, `final.py` (gap-fill precision) and the two `diag_*` scripts. All of this is disclosed.
- The four extra clips were scored but never rendered.

**Tuning is disclosed but partly in-sample.**
- All 74 runs are logged, and selection was on fold A.
- The headline "all-pseudo" CIs include fold A.
- On fold B alone, from the candidate's own log #74, the result still holds: dF1@4 -0.0009 and tip jitter 0.916 vs 1.624.

**Lag test (new; `verify_lag.py`, `score_lag.py`, `boot_stride.py`).**
- **Setup:**
  - The pseudo move sequences were subsampled by stride s = 1, 2 and 3, so the motion per step is 1x, 2x and 3x, with dt scaled to match.
  - Each method was re-run on them.
  - Scoring uses the paper matcher.
  - CIs are a paired cluster bootstrap over split_group_id, 2000 resamples.
- **Why stride 2-3 matters:** at stride 2-3, tip motion per step is mostly 4-16 src px. That matches flip_i2, where raw H9 tips move 2-20+ src px per 0.5 s step. Stride 1 is slower than the real righting clip.

ΔF1@4 vs H9 [95% CI]:

| method | stride 1 | stride 2 | stride 3 |
|---|---|---|---|
| G2 (picked) | -0.0018 [-0.0077, +0.0049] | -0.0093 [-0.0214, +0.0007] | **-0.0162 [-0.0291, -0.0047]** |
| W3 (picked smoother) | -0.0023 [-0.0073, +0.0024] | **-0.0092 [-0.0205, -0.0006]** | **-0.0138 [-0.0254, -0.0037]** |
| One Euro (causal) | -0.0003 | -0.0035 | -0.0040 [-0.0099, +0.0009] |
| spec raw-ICP | -0.0013 | -0.0005 | -0.0014 [-0.0054, +0.0029] |

- **Fold B alone, stride 3:** H9 0.6549, G2 0.6354, W3 0.6370.
- **F1@8:** G2 stays flat or slightly up at every stride, because gap fills offset the losses. W3 falls by 0.003 at strides 2-3.
- **Tip error of matched arms (stride 3, GT tip motion 16+ src px):** H9 4.21, G2 5.07, W3 4.84, OE 4.41, spec 4.34.
- **Signed tip offset along the true motion (negative = behind):**
  - H9 -0.18 / -0.28 at stride 1 / 3.
  - One Euro -0.75 / -0.53. This is a real causal lag; One Euro's "closer to the previous GT" rate is 0.21 vs 0.16 for H9.
  - The offline RTS has no systematic lag (W3 -0.23 / -0.33). Its loss comes from neighbours being misregistered, not from delay.

**Real-clip check, no GT (`clip_lag_render.py`, `render2.py`, `displaced.json`).** For each method arm, I took the symmetric Chamfer distance to the nearest raw H9 arm in the same frame:

| method | flip_i2: frames with an arm > 8 crop px from every H9 arm | displaced arms | worst distance | sleepy_t04A displaced arms |
|---|---|---|---|---|
| G2 | 25 | 52 | 91 px | 0 |
| W3 | 19 | 34 | 81 px | 0 |
| One Euro | 10 | 16 | 23 px | 0 |
| spec raw-ICP | 0 | 0 | 7.2 px | 0 |

- **Where:** the displaced arms cluster at flip_i2 frames 124-133 (the righting itself) and around frames 38 and 62.
- **How far:** for raw arms moving more than 20 src px per step, the median offset of G2's tip from the H9 tip is 8.3 src px (p90 16.9). For spec it is 2.7.

## 3. Visual check (internal; approved clips only)

The renders are in `verify_smooth_gap/viz/`.

**flip_i2 frames 125-132 (`flip_i2_125-132.jpg`: H9 | G2 | One Euro; `flip_i2_W3spec_126-131.jpg`: H9 | W3 | spec).**
- H9 sits on the arms in every frame.
- **G2 and W3 trace arms where there is no arm:**
  - t127: two arms drawn in the water above the star, and one hanging below it.
  - t128-129: thin white gap-filled arms in empty water.
  - t130: a red arm floating to the left of the animal.
  - t131: an arm along the bottom that is not on any arm.
- **spec raw-ICP** stays on the body in every frame of this stretch.
- **One Euro** stays near H9, with small offsets on t131.
- **The candidate's own render missed this.** Its viz chose the 30 s with the most H9 link events (frames 7-67), which does not include this stretch, so the failure was not visible there.

**sleepy_t04A frames 118-126 (`sleepy_t04A_118-126.jpg`).**
- G2 arms lie on the arms and are visibly steadier.
- The gap fills at t122 restore the two arms H9 dropped, and they look correct.
- The duplicate copy along the long upper-left arm is still present. Smoothing does not remove it; it only steadies it.

## 4. Corrected claims

| claim in RESULT.md | corrected |
|---|---|
| "The smoother helps… accuracy is unchanged" | True at rest and for slow motion. False for fast motion: F1@4 -0.014 to -0.016 (CI excludes 0) at 2-3x the pseudo move speed, and arms off the body on flip_i2's righting. |
| "Lag on real righting cannot be ruled out" | Not a lag, but misregistration from the smoothed ICP increments. It is confirmed on flip_i2, frames 124-133. |
| Clip tip jitter -42 to -60% on flip | Partly real smoothing. In fast stretches, it also comes from arms that were moved off the animal and then smoothed. |
| Gap filling G = 2 | Good at rest. On flip, it adds open-water arms during the righting (59% precise at 8 px overall). |
| One Euro | Real causal lag (signed offset about -0.5 to -0.75 px along the motion), but accuracy is within noise and arms are displaced at most 23 px. |
| spec raw-ICP ("reported in full") | The safe smoother for moving animals: 0 displaced arms, F1@4 flat at every stride, about half the jitter gain. |

**Recommendation.**
- Use `smooth_rts_specICP` (raw ICP) for flip and righting footage.
- smooth_inc and G2 gap filling may be used for resting, sleepy footage only.
- Alternatively, gate smooth_inc on motion: fall back to raw ICP when the ICP increment or the link cost spikes.
- Do not report the G2 pick as general-purpose.
