# VERIFY: byte_hyst (adversarial check, 2026-11-26)

**Verdict: the result reproduces and the gain is real, but it is smaller and less clean than RESULT.md suggests.** The count-flicker reduction is genuine. It is not bought by dropping arms, freezing or geometric lag. It does have two costs that the report does not show:
- **Re-entry lag.** The EMA delays an arm's return after a score dip, as well as its exit.
- **Ghost and duplicate arms during fast motion.** Proposals scoring as low as 0.13 get emitted.

Accept it as the online count-stabiliser, with those caveats stated. Do not describe it as "no accuracy cost".

All verifier code and outputs are in the scratchpad (`scratchpad/vbyte_own/`: `vbyte.py`, `vbyte.json`, `vrender.py`, rendered `r_*.jpg`). The only file written in this folder is this one.

## 1. Re-run: numbers match exactly
- **Harness re-run.** `harness/evaluate.py` on `runs/chosen_online/{preds_pseudo.json, preds_clips/}`, written to the scratchpad, gives an identical summary line. All 1413 numeric fields of the metrics json match `runs/chosen_online/harness_metrics.json` (the only differences are the method name and the wall time).
  - `pseudo F1@8 0.8229 F1@4 0.6367 (f0 0.8193) |dn| 0.275 ev/100 4.84 ... ACCURACY ok STABILITY better (12 sig better / 0 sig worse of 14 vs h9)`
- **Independent regeneration.** I re-ran `cand.process` with the chosen config, the exact 100-point Chamfer (`exact=True`, so no coarse pre-screen), freshly computed ICP motions (not `cache/motions.pkl`) and no candidate caches.
  - All 5120 pseudo frames: 0 arm-count mismatches, 0 id mismatches, max |Δcoord| 0.005 px (the 2-decimal rounding).
  - flip_i2 and sleepy_t04A: 0 count mismatches.
  - So deviations 2 (coarse pre-screen) and 4 (own runner) change nothing.
- **Selection.** Recomputed from `logs/all_configs.tsv`. Under the pre-registered rule, the winner is `tb0.35_mh2_ma0_g12` (objective 0.415). Under the post-hoc recall guard, it is the chosen `tb0.31_mh1_ma2_g16` (0.553), as reported.
  - The recall guard was added after seeing results. This is disclosed, and it makes the choice more conservative, not less.

## 2. Degeneracy, lag, leakage
- **No GT leakage or test data.** `cand.py` sees only `api` units (no labels). The only label use is pseudo scoring in `sweep.py`/`final.py`, which is expected. Nothing references `test_locked`.
  - Tuning used fold A plus the approved clips flip_i2 and sleepy_t04A. Those clips are also headline numbers, which is disclosed.
  - Fold B (held out) and the 4 extra clips were not used for selection, and they show the same direction.
- **No freezing.** All 0 of 43k output arms differ from the current frame's own H9 proposal (`curves(f)[k]`). Every arm is a current-frame proposal, never a carried or warped curve, so geometric lag is impossible by construction.
- **Lag measured on pseudo move** (known motion, frame strides 1/2/3 = 1×/2×/3× motion per step), H9 → byte:
  - F1@8: 0.8007/0.8005/0.7995 → 0.8027/0.8032/0.8033.
  - F1@4: 0.6044/0.6054/0.6041 → 0.6048/0.6037/0.6038.
  - Fraction of tips closer to the previous GT than to the current GT: 0.160/0.151/0.149 → 0.157/0.150/0.149.
  - Signed tip error along the motion: −0.18/−0.21/−0.28 → −0.12/−0.16/−0.23 px (no added lag).
  - Precision falls more as the motion grows: P@8 0.8925 → 0.8922 at stride 1, but 0.8927 → 0.8857 at stride 2 and 0.8911 → 0.8855 at stride 3.
- **Arm counts.** On pseudo, byte has 43,317 arms against H9's 43,009, so nothing is dropped in aggregate. But the gains and losses are not one-way. Counting GT arms hit at 8 px:
  - byte gains 628 GT hits and loses 412.
  - 680 H9 arms (1.6%) have no byte arm within 8 px. 376 of them are real GT arms that byte misses entirely (0.73% of GT; 188 in fold A, 188 in fold B).
- **Re-entry lag (not reported in RESULT.md).** When H9 re-acquires a GT arm after a dip (1451 events), byte has that arm on the same frame only 78% of the time (1138). In 390 of those 1138 cases byte had bridged the dip.
  - On sleepy_t04A, byte suppresses 104 H9 arms in 97 frames, with scores up to 0.40 (28 of them ≥ 0.35). flip_i2 has none.
  - The mechanism is the same in all 104 cases. A live track kept alive on low-score matches (down to 0.10, never deleted while matched) has EMA < 0.31. It wins the stage-1 match for the returning confident proposal, which blocks a new birth, and the track is not emitted until its EMA climbs back.
  - This is the symmetric side of EMA hysteresis. Births at sequence start are not delayed: 1368 of 1382 GT arms are first detected on the same frame by both methods.

## 3. Visual check (approved clips only; renders in the scratchpad)
- **sleepy_t04A, t 65–68 s.** byte holds 12 arms where H9 goes 12 → 13 → 12. The suppressed H9 arm at 66 s is a short stub beside an existing short arm, which looks like a duplicate, so this suppression is good. At 68 s byte keeps a second arm into the bottom-right corner on a low score, and it looks like a real arm.
- **sleepy_t04A, t 237–240 s: a real arm is lost for 3 s.** H9 traces a short arm running down from the disc at 237, 238 and 239 s (scores 0.35, 0.33, 0.35). byte omits it until 240 s, because the absorbing track has EMA 0.29.
- **sleepy_t04A, t 163–165 s.** byte adds a short low-score stub next to the left short arm. It is ambiguous, probably a duplicate. Near-duplicate pairs (Chamfer ≤ 10 px) on sleepy are 233 for H9 and 239 for byte, so the long-arm duplicate that blinks on and off is not fixed (consistent with dup-blink being unchanged).
- **flip_i2, t 359.0–359.5 s (the flip): clear failure.**
  - At 359.0 s H9 traces 2 arms. byte emits 6, including 3 near-parallel magenta curves stacked on the single up-right arm, one of them running off the body into the water.
  - These are proposals scoring 0.13, 0.17, 0.22 and 0.26, emitted because their tracks' EMAs (0.37–0.49) still carry the pre-flip confidence.
  - At 359.5 s, 2 low-score arms remain, one of them ending in the water above the arm.
  - The final 5 px NMS does not catch these, because they are about 10 px apart.
- **flip_i2, t 390–393 s.** Mixed results. At 390.0 s byte recovers a real upper-left arm that H9 missed. At 391.0 s it adds a squiggly stub, and at 393.0 s a zig-zag curve that is not arm-shaped.
- **Arms entering view.** No arm coming into view on flip_i2 is lost: 0 suppressed H9 arms on that clip.
- These failures are rare: low-score arms are 1.4% of flip_i2 output and runs last at most 3 frames. But they are exactly what a viewer notices during a flip. They are consistent with the low-score P@8 of 0.62 / P@4 of 0.32, and with the jump and tip-jitter increases on flip_i9 and sleepy_t06C.

## 4. Corrected verdict
- **Reproduced, exactly.** Pseudo |dn| 0.530 → 0.275, sleepy_t04A 0.553 → 0.304, flip_i2 0.223 → 0.146. Accuracy is within guardrails (F1@8 +0.002, F1@4 +0.001 n.s.).
- **The stability gain is real.** It is not degenerate (no freezing, no geometric lag, net recall +0.4 pt), and it holds on fold B and the 4 held-out clips.
- **Qualifiers missing from RESULT.md:**
  1. Arms are swapped, not only added. The method drops 0.7% of GT arms that H9 found, mostly confident arms coming back after a dip (re-entry lag up to about 3 frames), and recovers about 1.2% that H9 missed.
  2. During fast motion it emits ghost and duplicate arms from proposals scoring as low as 0.13. tau_lo = 0.10 is too permissive.
  3. It does not fix the sleepy duplicate blink. flip_i2 link events are unchanged (n.s.).
- **Suggested fixes, untested:**
  - Raise tau_lo to about 0.2. Stage 1 shows this costs little |dn|.
  - Always emit a stage-1 match whose own score is ≥ tau_hi, whatever its track EMA, to remove the re-entry lag.
  - Cap how far s_t may sit below the EMA before a continuation is emitted.
