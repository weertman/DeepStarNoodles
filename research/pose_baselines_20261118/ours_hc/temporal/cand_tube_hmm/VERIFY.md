# VERIFY: tube_hmm (adversarial check, 2026-11-26)

**Corrected verdict: the result reproduces, and the method is a real stability gain at rest. It does not improve accuracy, and in fast motion it deletes real arms.** It is safe for resting footage such as the Sleepy Stars backcast. It needs a fix before it is used on footage of moving or righting animals.

## 1. Re-run
- **Saved predictions.** I ran the harness `evaluate.py` unchanged on `results/tube_hmm/preds_*`. The summary line is byte-identical to the reported `metrics.json`: pseudo F1@8 0.8242, F1@4 0.6375, |dn| 0.060, ev/100 2.20; `ACCURACY ok STABILITY better (12/0 of 14)`.
- **From scratch.** I regenerated every prediction through `api.iter_units('h9', internals=True)` and `cand.process`, with no cached builds and the chosen kwargs. All 5120 pseudo frames and all 6 clips are identical to the saved predictions (max diff ≤ 0.01 px).
- **Numbers.** Every headline number in the claim matches.

## 2. Leakage, tuning and degeneracy
- **No test data.** Nothing references `test_locked` or test labels. `cand.py` sees no GT, because the API exposes none. GT is used only through the harness's fold-A pseudo guardrail, which is sanctioned, and in provenance counts that are reported but never selected on. Event renders exist only for flip_i2 and sleepy_t04A.
- **Tuning is disclosed but in-sample.**
  - tau 0.29 is a logged deviation, chosen on fold A.
  - sleepy_t04A |dn| is part of the selection objective, so its gain is in-sample.
  - The pooled 160-sequence "F1@8 +0.0032, CI excludes 0" includes the tuning fold.
- **Held-out fold B (my paired group bootstrap):**

  | metric | difference | 95% CI | significant |
  |---|---|---|---|
  | F1@8 | +0.0031 | [-0.0015, +0.0087] | no |
  | F1@4 | +0.0008 | [-0.0031, +0.0055] | no |
  | R@8 | +0.0018 | [-0.0057, +0.0086] | no |
  | \|dn\| | -0.514 | — | yes |
  | events per 100 | -7.98 | — | yes |

  - Fold B move regime: R@8 -0.0087 [-0.0188, +0.0001], F1@8 -0.0036 (not significant).
  - **So "fold B confirms it" holds for stability only. Accuracy is neutral, not a gain.**
- **No freezing and no lag, by construction.** Observed arms are emitted as H9's own polyline, or as the raw proposal when it is sub-threshold. Nothing is smoothed.
- **Lag test on pseudo move sequences.** For each TP arm I compared its Chamfer distance to the current GT with its distance to the previous-frame GT at that scene position:

  | | d(current GT) | d(previous GT) | fraction closer to previous |
  |---|---|---|---|
  | method | 3.112 | 3.510 | 0.376 |
  | H9 | 3.121 | 3.516 | 0.376 |

  There is no lag. The pseudo move regime is gentle, though: the previous and current poses differ by only 0.4 px of Chamfer.
- **Arm count.** Pseudo rest: 8.72 arms per frame vs H9 8.63 (GT 10.04). Pseudo move: 8.03 vs 8.16 (GT 10.03). sleepy_t04A: 10.63 vs 10.54. On average the method does not drop arms.

## 3. Visual check (renders in the session scratchpad `v/viz/`, not copied here)
- **sleepy_t04A, frames 31–46 and 200–240.** The arms look right and stable.
  - The H9 arms it removes are mostly the third curve in the ambiguous raised cluster against the tank wall, or a doubled short curve near the disc. These are ambiguous, and the removals are plausible.
  - The sub-threshold arms it adds (orange) mostly follow real arm edges. One long right-hand arm at t200 looks real and is missed by H9.
  - A few short added stubs near the disc are questionable.
- **flip_i2, frames 97–104.** It fills one real upper-left arm across t99–101, which is good. At t102 and t104 it drops 1–2 real H9 arms, and at t102 it adds an interpolated duplicate.
- **flip_i2, frames 60–67 and 125–131. This is the failure.** During the fast righting moves it removes arms that H9 traced correctly:

  | frame | H9 arms | tube_hmm arms |
  |---|---|---|
  | t62 | 5 | 2 |
  | t63 | 7 | 4 |
  | t64 | 7 | 5 |
  | t65 | 8 | 4 |
  | t128 | 4 | 3 |
  | t129 | 6 | 3 |
  | t130 | 6 | 3 |

  - The arms it removes are clearly visible and correctly traced by H9.
  - The interpolated "gap" arms it inserts there (magenta) lie off the arms.
- **Cause.** Linking fails during fast motion, so each arm becomes a 1–2-frame tube. The birth and death padding then costs min(c_sw, beta_gap) = 0.5 at each end, 1.0 in total. That outweighs the evidence of beta·Δlogit unless s > ~0.75. In flip_i2, 30 tubes containing H9 arms are switched off entirely; 28 are 1–2 frames long, and their median score is 0.45.
- **The same pattern appears on the clips I did not render.**
  - Frames with at least 3 fewer arms than H9: flip_i2 5, flip_i3 3, flip_i9 1.
  - Interpolated arms lying within 8 px of any H9 arm in the same frame: 1/10, 0/4 and 0/5 on the flip clips, against 0.75–0.93 on the sleepy clips.
- **Why the harness misses it.** The pseudo move regime is too gentle to reproduce this, and |dn| averages it away: flip_i2 |dn| is 0.210 vs 0.223.

## 4. Other checks
- **Forward vs reversed runs.** They are not identical: 86% of pseudo frames match, and 592/600 sleepy_t04A frames. This is disclosed.
- **Twin rule.** It never fired. This is disclosed and harmless.
- **Spec expectation.** The spec expected flip |dn| of about 0.16. It was not met (0.210); byte_hyst gets 0.134 on flip_i2.
- **Costs.** Tip jitter rises by +0.07 px on pseudo (significant on fold A and pooled) and by +0.3–0.45 source px on two internal sleepy clips. Duplicates are held steadily at rest: dup/100 +0.44 on fold-A rest.

## Corrected verdict
- **Stability.** Reproduced and real, including on held-out fold B and the held-out internal sleepy clips. At rest it is the strongest so far: |dn| about 0.06 on pseudo vs 0.27–0.29 for byte_hyst, and about 0.09 on sleepy_t04A.
- **Accuracy.** Neutral. There is no significant gain on held-out data, so do not claim "accuracy-positive".
- **Motion.** In fast motion it deletes correctly traced arms in bursts and inserts misplaced interpolated arms. The pseudo-video guardrail cannot see this.
- **Use.** Use it offline on resting footage.
- **Fix before using it on moving animals, then re-verify on flip_i2 and the internal flip clips:**
  - never switch off an H9-kept arm (s ≥ 0.31) whose tube is only 1–2 frames long, or drop the birth/death padding when the neighbouring link failed;
  - skip interpolation when the composed ICP is unreliable, for example when its residual is high or when the gap brackets a large crop change.
