# VERIFY: selftrain_tc (adversarial check, 2026-11-26)

**Corrected verdict: no stability gain. The method as specified is a null result, as the candidate reported. The
"better (3 sig / 0 worse)" for the sharpened extension does not survive two controls:**
- **Deployable path.** Run through the real CUDA-graph Predictor and compared with H9 on the same path, it scores
  **mixed (1 better / 1 worse)**.
- **Matched-tau control.** Against plain H9 with tau lowered to give the same arm count (tau 0.303, no training), it
  scores **worse (0 better / 3 worse)**.

Plain H9 with tau lowered to 0.2918 (no training at all) also earns "better (3 / 0)". The extension's apparent
gain is therefore mostly a threshold shift plus noise from the numeric path. Do not ship `model/h9_selftrain_tc.pt`.

All my scripts and outputs are in the scratchpad (`.../scratchpad/vst/`). Nothing else under `temporal/` was written,
and no test data was opened.

## 1. Re-run of the eval command
`harness/evaluate.py --method x_sh05_s4500_tcm ... --ref h9` on the candidate's saved predictions reproduced
`results/x_sh05_s4500_tcm/metrics.json` **exactly**: 1415 values, 0 differences other than `seconds`.
Summary line: pseudo F1@8 0.8234 / F1@4 0.6354, |dn| 0.530, events 9.02, dup-blink 1.15; flip_i2 |dn| 0.185;
sleepy_t04A |dn| 0.486 and events 5.77; STABILITY better (3/0).

Checkpoint diff: `model/h9_selftrain_tc.pt` differs from `h9_b_hydra640_ft16_ep016.pt` only in `arm.sref.*` and
`arm.score.*` (513,409 parameters). Geometry is therefore identical, as claimed.

## 2. Independent re-inference through the real Predictor (CUDA graphs, batch 4)
I ran pseudo (5120 frames) plus all 6 clips through the model folder's own `predictor.py`. The table counts
significant (sig) differences, out of 14 votes, against each reference.

| comparison (same real path for both) | verdict | notes |
|---|---|---|
| **null:** H9 real path vs H9 harness cache (same weights) | worse (0/1) | flip_i3 \|dn\| +0.063 sig; dup-blink +0.066 sig. Numerics alone produce "significant" flip-clip \|dn\| swings of ±0.06. |
| chosen (tau 0.2918) vs H9 (tau 0.31) | **mixed (1/1)** | Only sleepy_t04A events are better (−0.65). flip_i9 events are worse (+0.82). flip_i2 \|dn\| −0.026 and sleepy_t04A \|dn\| −0.033 are no longer sig. Dup-blink +0.15 sig (worse). |
| H9 at tau 0.2918 (no training) vs H9 at 0.31 | **better (3/0)** | sleepy_t04A events −0.41; sleepy_t06C \|dn\| −0.064 and events −0.58. Dup-blink +0.25 sig. F1@4 −0.003 sig. |
| chosen vs H9 at tau 0.2918 | worse (1/2) | |
| H9 at tau 0.303 (pseudo 8.53 arms/frame, vs 8.49 for chosen) vs H9 at 0.31 | same (0/0) | |
| **chosen vs H9 at tau 0.303 (arm-count matched)** | **worse (0/3)** | flip_i3 \|dn\| +0.088; flip_i9 events +0.68; sleepy_t06C events +1.29. The two approved clips trend better but are not sig: flip_i2 \|dn\| −0.026 [−0.063, +0.006]; sleepy_t04A \|dn\| −0.030 [−0.100, +0.033], events −0.51 [−1.16, +0.09]. Pseudo accuracy is equal. |

On the deployable path, the cached-path sleepy_t04A gain (|dn| 0.553 → 0.486) shrinks to 0.543 → 0.509. Its CI
includes 0.

## 3. Degenerate stability, lag and leakage
- **No arm dropping and no freezing.** Pseudo arms per frame: 8.49 vs 8.40 for H9. Pseudo recall@8 in the move
  regime: 0.737 vs 0.726. Clip arm counts are within ±0.2.
- **No lag.** This is structural, because the model is per-frame and online. On pseudo move frames with GT motion
  ≥ 2 px (n = 4521), the Chamfer to GT at t is 3.14 px (H9 3.13). The Chamfer to GT at t−1 is 4.25 (H9 4.23). The
  share of arms closer to the previous GT is 0.272 (H9 0.271).
- **Re-acquisition is unchanged.** A GT arm missed at t−1 is found at t in 11.95% of cases (H9 11.87%).
- **No test data was used.** `extract_unlab.py` reads only the provenance columns of `splits/test_index.csv`, to
  exclude trial–cameras, as the spec allows. Nothing under `test_locked/` is referenced. Training never touches the
  pseudo-video labels. The unlabelled sources exclude the eval trial–cameras, the val/test trial–cameras, the
  animals i2, i3 and i9, and C0380/C0392.
- **Selection and tuning issues.** The candidate disclosed most of these, but they matter for the verdict:
  1. The sharpen extension was designed after the spec grid failed. It was motivated by a score-volatility
     diagnostic on the evaluation clips (sleepy_t04A).
  2. Step 3000 was scored on the clips (17:08–18:08) before step 4500 was chosen (18:23). The strict-rule pick,
     step 500, was evaluated afterwards (18:37) and scored "same".
  3. The post-hoc "within 0.0025" band admits step 4500 by 0.0001 at F1@4: 0.6349 in the monitor against a bound of
     0.6348. With the candidate's own official matcher (0.6346), step 4500 falls outside the band.
  4. Under the spec guardrail at tau 0.31, steps 4000 and 4500 have EMA F1@8 of 0.8164 and 0.8159, both below
     0.8168. The run would have aborted at 4500. The checkpoint survives only because of the count-matched
     guardrail, which is the candidate's own deviation 7.
  5. About 12 configurations or checkpoints were scored on the same 14-vote verdict with no multiplicity correction.
     The 3/0 result is the best of that set.
- **Deployable-path cost.** Val F1@4 is −0.0040 against H9 (0.6351 vs 0.6391), close to the 0.005 guardrail. The
  candidate disclosed this.

## 4. Visual check (approved clips only: flip_i2 and sleepy_t04A; H9 left, chosen right)
- **flip_i2.** Only 6 of 159 frames differ at all, so the claimed flip_i2 |dn| gain rests on those 6 frames.
  - The chosen model recovers a real arm that H9 missed at t99 and t107.
  - At t155 it recovers two lower arms that H9 missed.
  - At t100 it removes an H9 duplicate along the left arm.
  - At t35 it adds a short false stub.
  - Geometry is identical everywhere else.
  - It does not lose arms coming into view.
- **sleepy_t04A** (253 of 600 frames differ):
  - **Good:** frames 146–162. The chosen model drops a persistent short false stub that H9 places beside the disc.
  - **Bad:** frames 16–21. It adds a second, near-parallel trace along the long raised upper-left arm. That is
    exactly the "duplicate copy along a long arm" failure, and it matches the significant rise in pseudo dup-blink.
  - The remaining arms look correct, and the shared arms are pixel-identical.

## 5. Bottom line
- The numbers in the candidate's own report reproduce exactly.
- The extension's stability claim does not survive the deployable inference path or a tau-matched H9 control.
- The spec-faithful runs are null, as the candidate already reported.
- The candidate's verdict says the method as specified does not help and the extension is mixed. That is roughly
  right, but too generous to the extension. The extension is best described as a **null result**: arm-count-matched
  H9 is equal or better, dup-blink is worse, and byte_hyst alone dominates it.
