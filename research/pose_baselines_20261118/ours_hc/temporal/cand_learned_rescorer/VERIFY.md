# Adversarial verification: learned_rescorer (chosen `B_causal_nod4_hyst0.2`), 2026-11-26

**Corrected verdict: confirmed, with caveats.** The rescorer gives a real stability gain, and that gain does not come from dropping or freezing arms. Accuracy is neutral rather than improved. There are four costs the candidate did not fully report:
- a start-up dip after every gap;
- a lag of up to 5 frames before it accepts some newly appearing arms on resting clips;
- a pseudo-video guardrail that cannot see appearing or disappearing arms;
- a configuration chosen on the evaluation numbers. A nested check shows this barely biases the result.

Most of the gain comes from temporal smoothing of H9's score plus hysteresis. The learned classifier itself is no better than H9's score (AUC 0.919 vs 0.921).

My scripts and outputs are in `temporal/verify_learned_rescorer/`: `verify.py`, `nested_select.py`, `render.py`, `verify_results.json`, `nested_select.json`, `rerun/` and `viz/`.

## 1. Reproduction
I re-ran the candidate's exact eval command (`run_postproc.py ... --kwargs '{"model": "models/B_causal_nod4_hyst0.2.pkl"}'`), writing to `verify_learned_rescorer/rerun/`.

- **Summary line:** identical. `pseudo F1@8 0.8233 F1@4 0.6373 (f0 0.8100) |dn| 0.265 ev/100 4.72 ... sleepy_t04A |dn| 0.204 ev 2.37 ... ACCURACY ok STABILITY better (11 sig better / 0 sig worse of 14 vs h9)`.
- **Full metrics:** I compared every float in `metrics.json` against `results/FINAL_cand_learned_rescorer/metrics.json`. There are 0 differences.
- **Reported numbers:** all the numbers I checked in the claim and in RESULT.md match. That covers the pseudo F1, |dn| and events, the clip |dn| and events, and frame-0 F1@8 of 0.810.

## 2. Leakage, test data and undisclosed tuning
- **Test data:** no script references `test_locked`.
- **Ground truth:** only `train.py` (labels), `val_single.py` (real-val scoring) and my checks read GT. `process()` and `features.py` read cached H9 internals only. `build_feats.py` opens `labels.jsonl` only for uid, time and crop.
- **Route B out-of-fold:** genuine. Each pseudo sequence is scored by the fold model trained on the other split_group_id fold, with theta picked by a nested 3-fold OOF inside the training fold. The clip model is trained on all val pseudo, which is fine because the clips are unlabelled.
- **Selection on reported numbers (disclosed, but it is selection):** about 26 configurations were scored with the harness on the same val pseudo OOF predictions and clips, and the winner was picked from that table. A theta override chosen on val pseudo was correctly not selected. To test for selection optimism, I applied the candidate's own rule (both F1 point estimates >= H9, then lowest |dn|) to one cross-fit fold and read the other fold (`nested_select.py`):
  - **Select on fold 0, read fold 1:** it picks `B_causal_hyst0.2` (the D4 sibling). Fold 1 gives F1@8 0.8208 vs H9 0.8165, F1@4 0.6039 vs 0.5985, |dn| 0.293 vs 0.550.
  - **Select on fold 1, read fold 0:** the same config. Fold 0 gives 0.8302 vs 0.8256, 0.6778 vs 0.6741, |dn| 0.247 vs 0.510.
  - **So:** the held-out halving of |dn| survives honest selection. The chosen no-D4 config itself is marginal on fold 1 for F1@8 (0.8158 vs 0.8165, F1@4 0.5998 vs 0.5985), so call it accuracy-neutral, not accuracy-positive.
- **Val is now training data for the rescorer:** Route B learns from val GT through the val pseudo-video. Any later val number for a rescorer variant must be cross-fit, as `val_single.py` does for B_sf. The chosen temporal model has no real-val readout; only its single-frame siblings do.

## 3. Degenerate stability checks
- **No freezing or geometric smoothing.** All 21,832 output arms checked (40 pseudo sequences plus both approved clips) are the frame's own H9 proposals, with max deviation 0.005 px from rounding. So geometric lag is zero by construction. On the move regime, the matched Chamfer error for GT arms that both methods match is 3.034 px vs H9's 3.035 px (n = 17,642).
- **No arm dropping.**
  - Pseudo count bias (predicted minus GT per frame) is -1.54, against H9's -1.63.
  - On the clips, the rescorer covers 96.4% of H9's kept arms on sleepy_t04A and 99.7% on flip_i2; the internal clips are 95–99%.
  - Arms the rescorer keeps that H9 did not are 1.2–5.1% of its output.
- **Start-up cost (under-reported).** Pseudo recall@8 by frame index, rescorer vs H9:

  | frame | rescorer | H9 |
  |---|---|---|
  | t = 0 | 0.726 | 0.756 (-3.0 points) |
  | t = 1 | 0.743 | 0.750 |
  | t = 2 | 0.757 | 0.761 |
  | t ≥ 3 | 0.758–0.763 | 0.750–0.754 (about +0.8–1.3 points) |

  The candidate reported this as frame-0 F1 0.810 vs 0.819. The dip recurs after every detection gap on real footage.
- **Lag in accepting new arms.**
  - **Pseudo (GT arms that H9 newly detects at t after missing them at t-1):** the rescorer has 74% of them at t. For H9 onset runs that last 3 frames or more, the rescorer picks up 87% at once, 5% one frame late, 4% two or more frames late, and 3.5% never.
  - **Real clips (H9 tracks that start mid-run and last 10 frames or more):**

    | clip | tracks picked up at once | tracks delayed ≥ 3 frames | never picked up |
    |---|---|---|---|
    | flip_i2 | 22/22 | 0 | 0 |
    | sleepy_t04A | 86% | 12% (up to 5 frames = 5 s; e.g. a track starting at idx 244 that H9 then holds for 356 frames) | 0 |
    | sleepy_t04B | 72% | 17% | 0 |

- **Guardrail blind spot.** In the pseudo-video the GT arm count is constant in all 160 of 160 sequences, and occluded arms still count. A model trained and scored on it is therefore always rewarded for persistence and hysteresis. Nothing measures arms that really come into view or leave. The clip proxy above is the only evidence on this, and it shows delays on resting clips but none on the flip clips.
- **Hysteresis also keeps arms H9 drops:** at H9 offsets, where GT is still present, the rescorer keeps 36%. In the pseudo-video this is a correct recovery. On real video it would also hold a disappearing arm for a frame or two at p >= 0.35, but only as a current-frame proposal.

## 4. Visual check (approved clips only; `verify_learned_rescorer/viz/`)
- **flip_i2, idx 39–44 and 106–111 (righting, arms coming into view):** the rescorer and H9 are identical or nearly so. Newly visible arms appear in the same frame; at idx 40 the rescorer has one arm a frame earlier. Both miss the same faint arms. The traces are correct and not lagged.
- **sleepy_t04A, idx 286–291:** the rescorer gives counts of 10/11/10/11/10/11 against H9's 9/11/11/12/11/12. It holds the upper-right arm that H9 drops at idx 286 and leaves out a blinking short trace at lower left. The kept arms look right.
- **sleepy_t04A, idx 241–246 (the worst delay):** from idx 244, H9 adds 3–4 short arms in the blurred, crowded lower-left corner against the glass, and the rescorer suppresses them for 5 frames before taking them up. In the raw image (`sleepy_246_raw_zoom.jpg`) I cannot tell whether they are real foreshortened arms or duplicates. Treat this as the clearest case where the rescorer may delay real arms.

## 5. Corrected verdict
**Helps, confirmed for stability.** On the pseudo-video, |dn| falls from 0.53 to 0.27 and events from 9.0 to 4.7 per 100. On sleepy_t04A, |dn| falls from 0.55 to 0.20 and events from 6.5 to 2.4. The gain survives a nested selection check and is not caused by dropping or freezing arms.

**Accuracy is neutral, not a gain:** F1@8 +0.002 and F1@4 +0.001, neither significant, and slightly negative on one held-out fold.

Costs to state alongside the result:
1. Recall falls about 3 points on the first frame of every run, recovering by t = 2.
2. On resting footage, 12–17% of newly appearing H9 arm tracks are accepted 3–5 frames late, which can be up to 5 s.
3. The pseudo guardrail cannot detect appearance or disappearance errors.
4. The added latency is 70–110 ms per frame on CPU in unoptimised numpy.
5. Most of the effect is score smoothing plus hysteresis. The learned part adds lower dup-blink and the F1@4 margin over a hand-set EMA rule; the D4 sibling `B_causal_hyst0.2` would be the honest nested pick, at the cost of a D4 pass.
