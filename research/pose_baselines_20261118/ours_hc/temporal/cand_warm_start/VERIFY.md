# VERIFY: candidate `warm_start` (fp_icp_d0.08_k0), 2026-11-26

INTERNAL. Adversarial check by a separate agent. Only the two approved clips (flip_i2, sleepy_t04A) were rendered.
The verifier scripts live in this session's scratchpad (`.../scratchpad/vws/`: `pseudo_check.py`, `pseudo_check2.py`,
`haus.py`, `clip_check.py`, `dups.py`, `render_sheet*.py`). Nothing in this folder was changed except this file.

## Corrected verdict

**The gain is real and reproduces, but it is modest and limited to resting stars. Its mechanism is score hysteresis,
and part of the "stability" comes from holding duplicate arms on.** It is not a fix for the target failure (no seed
during righting). A cheap post-processor on cached H9 outputs (`cand_byte_hyst`) is more stable at equal or better
accuracy. Recommendation: do not adopt it as the temporal method. Keep it as a negative or secondary result. The spec's
joint fusion failing on H9's one-to-one score head is a useful finding in its own right.

## 1. Numbers reproduce

- I re-ran `harness/evaluate.py` on `final/preds_pseudo.json` and `final/preds_clips/`. All 1304 leaf values match
  `final/metrics.json`; only wall time differs. The summary line is identical:
  `ACCURACY ok STABILITY better (9 sig better / 0 sig worse of 14 vs h9)`.
- An independent recount with the paper matcher gives:

  | F1 | H9 | warm start |
  |---|---|---|
  | F1@8 | 0.8210 | 0.8242 |
  | F1@4 | 0.6359 | 0.6345 |
  | fold A F1@8 | 0.8313 | 0.8353 |
  | fold A F1@4 | 0.6291 | 0.6288 |
  | fold B F1@8 | 0.8121 | 0.8145 |
  | fold B F1@4 | 0.6418 | 0.6394 |

  These equal the RESULT.md fold table, which confirms the fold definition.

## 2. Degenerate stability, lag, leakage

**No arms are dropped.** Every H9 arm on every clip frame is accounted for in the warm-start (WS) output:

| clip | identical | replaced by a prior within 5 px Chamfer | fresh copy < 1 px off (bf16 noise) | lost |
|---|---|---|---|---|
| flip_i2 | 944 | 33 | 89 | 0 |
| sleepy_t04A | 4422 | 1844 | 55 | 0 |
| sleepy_t04B | 2127 | 2585 | 54 | 0 |

The other clips are similar.
- Arms per frame never fall: pseudo 8.70 vs 8.40 (GT 10.03); sleepy_t04A 10.91 vs 10.54.
- On the clips, every H9 arm appearance (a new arm more than 16 px from all of the previous frame's arms) is present in
  WS: 0 missing across 6 clips. Arms that come into view are not lost.

**No lag.** On the pseudo-video's move regime, I compared prior-derived arms with the H9 arm on the same GT arm, using
the known motion:

| motion | pairs | prior error to GT_t | H9 error to GT_t | prior error to GT_t-1 | H9 error to GT_t-1 | closer to the previous frame (prior / H9) |
|---|---|---|---|---|---|---|
| ≥ 2 px | 925 | 3.84 | 3.89 | 4.70 | 4.73 | 33% / 35% |
| ≥ 5 px | 56 | 4.02 | 4.03 | 8.00 | 7.85 | 11% / 12% |

H9's refiner re-fits the priors to frame t. Pseudo motion is small, however, and only 56 pairs exceed 5 px.

**Large motion is not tested by priors at all.** On flip_i2, priors make up only 3% of output arms, and the righting
frames trigger ICP resets (frames 37-38, 62-66 and 127-131), so WS reduces exactly to H9 there.

**No frozen arms.** Prior-only arms (no H9 arm within 8 px):
- On the clips they last at most 6 frames (median 1).
- On the pseudo-video, prior false positives with no H9 arm nearby: 651 arm-frames in 417 runs. The median run is 1
  frame and the longest is 17 frames.
- Prior false positives that only replace an H9 false positive: 2242.
- Rescued true positives that H9 missed: 1015.

**No leakage and no test data.** No code reads `test_locked`. GT (`pseudo/labels.jsonl`) is read only by `evalsub.py`
and `prior_stats.py` (scoring). The predictor and driver use `api.iter_units` (images, crops and times only).

**Tuning is disclosed but not clean.**
- The 46 sweep configs plus the preliminaries are all in `tuning_log.txt`, and every `runs/` folder is listed there.
- The delta range was extended past the spec after the results were seen.
- The selection rule was written after rounds 1-2.
- Fold B was used as a veto, so it is not a true hold-out.
- flip_i2, a reported clip, was used as a gate.
- The headline "all" numbers include fold A, which was tuned on.
- Effects are monotone in delta, so selection bias is probably small. Even so, no number here is a clean held-out
  estimate.

## 3. Shape costs the headline hides

**Duplicates are held on rather than removed.**
- On sleepy_t04A, near-duplicate arm pairs (Chamfer ≤ 15 px) go from 0.84 to 1.13 per frame, and frames with any such
  pair from 307 to 360. The on/off toggles of a duplicate fall from 69 to 43.
- Part of the |dn| and split/merge gain is therefore the duplicate staying on instead of blinking. This agrees with
  pseudo dup/100 rising from 1.29 to 2.04* and NMS-duplicate events from 8 to 32.
- Visual, frames 226-231: H9 draws the long upper-left arm as two lines in 2 of 6 frames. WS draws it as a closed
  two-line loop (blue prior plus amber fresh, converging at tip and base) in all 6 frames.

**Prior geometry is slightly worse.**
- One-sided Hausdorff to the same GT arm: 10.55 px for priors vs 10.01 px for H9. Priors are more than 5 px worse in
  3.6% of pairs and more than 5 px better in 1.4%. Mean Chamfer is equal (3.86 vs 3.88).
- On the clips, 4-24% of replacing priors differ from the H9 arm they replace by a Hausdorff distance of more than 8 px.
  The 4% is sleepy_t04A; the flips are 15-24%.
- Visual, sleepy_t04A frames 75-78: prior id 21 (age 11-13) replaces H9's upper long lower-right arm. It sags about
  7-10 px toward the neighbouring arm along its middle, while H9 traces both arms cleanly. At frame 78 the fresh arm
  returns and three curves cover two arms.

## 4. Visual check (approved clips only, H9 above, WS below)

- **sleepy_t04A, frames 74-79 and 226-231:** WS has the same or one more arm than H9. The extra arm is usually the
  persistent duplicate on a long arm, or the sagging prior described above. The other arms are identical or within a
  pixel.
- **flip_i2, frames 698-703 (calm):** identical except a single prior arm per frame, near-identical to H9's arm. In
  frame 703 the prior is straight where H9 has a tip hook.
- **flip_i2, frames 714-719 and 806-811 (righting):** ICP resets, so WS is exactly H9. The arms H9 misses (2-4 visible
  of 7) are still missed, and arms that reappear come back in the same frame as H9.

## 5. Context: a cheap alternative already does better

`cand_byte_hyst/runs/chosen_online` is an online post-processor on cached H9 outputs with no network re-run. These
values come from its own `harness_metrics.json` and were not verified here.

| metric | byte_hyst | warm start |
|---|---|---|
| pseudo \|dn\| | 0.275 | 0.418 |
| events/100 | 4.84 | 6.32 |
| dup_blink | 0.92 | 1.12 |
| F1@4 | 0.6367 | 0.6345 |
| flip_i2 \|dn\| | 0.146 | 0.197 |
| sleepy_t04A \|dn\| | 0.304 | 0.406 |
| tip jitter | 1.72 | 1.58 |
| F1@8 | 0.8229 | 0.8242 |

Warm start is better only on tip jitter and slightly on F1@8. It also costs about 1.35x H9's latency.
