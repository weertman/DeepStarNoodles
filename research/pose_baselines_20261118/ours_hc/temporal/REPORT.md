# Making H9's arm traces stable over time: what we tried and what to adopt (2026-11-26)

INTERNAL. Base model: H9, our best single-frame arm tracer (DINOv3 ConvNeXt-B trunk with fused heads). Every method below runs on top of H9.
- Seven candidates were built, and a separate adversarial verifier checked each one.
- One combination was built and checked by me only.
- Test data was never opened.

Figure: `comparison.png`. Videos: `final_compare_sleepy_t04A.mp4` and `final_compare_flip_i2.mp4`. Each video shows raw H9 on the left and the combination on the right, on every frame of the clip.

## Bottom line
- **H9's flicker is mostly a bookkeeping problem, not a vision problem.** The fixes that work need no retraining. They decide over time whether an arm exists, instead of deciding frame by frame.
- **Adopt now: the combination.** It is byte_hyst (score hysteresis per arm), followed by an RTS smoother that uses raw ICP alignment. Against raw H9:
  - Arm-count flicker |dn| halves:

    | data | raw H9 | combination |
    |---|---|---|
    | pseudo-video | 0.530 | 0.275 |
    | resting star | 0.553 | 0.304 |
    | righting juvenile | 0.223 | 0.146 |

  - Tip jitter falls: pseudo-video 1.67 to 1.32 px; real clips down by 0.9 to 1.6 source px.
  - Accuracy is unchanged on the pseudo-video: F1@8 0.823 vs 0.821, F1@4 0.636 vs 0.636.
  - The harness counts 13 of 14 stability votes significantly better and 0 worse.
  - It is offline, with a fixed 6-frame lag. byte_hyst alone is the online version.
- **For resting footage only:** tube_hmm, an offline on/off decision per arm tube, is the most stable option (resting star |dn| 0.092). It deletes real arms during fast righting, so it needs a guard before use on moving animals.
- **What no method fixed:**
  - During righting, some arms get no H9 proposal at all in some frames. This causes 68% of the count flicker on the flip clip.
  - On long arms, H9 often traces a second, near-parallel copy of the same arm. That copy blinks on and off and is still there.
- **Item 3, human-labelled video, was not needed for these decisions.** It would be needed to measure arms that really appear or leave, and lag during real articulation. The pseudo-video cannot measure either.

## 1. What the literature says (by family)

This answers your item 2.

**Post-hoc smoothing of keypoint trajectories.** These assume arms are already linked over time. They reduce jitter, not count flicker.
- Median, Savitzky–Golay and Gaussian filters: the standard offline smoothers.
- One Euro filter (Casiez et al., CHI 2012): causal and adaptive, with some lag.
- Kalman filter and RTS smoother: the offline RTS version is zero-phase.
- Ensemble Kalman Smoother in Lightning Pose (Biderman et al., Nat Methods 2024): uses ensemble variance as the uncertainty.
- SmoothNet: in its AIST++ table, offline filters cut acceleration error 5–6× at equal accuracy. Its own README warns about over-smoothing.

**Association and track lifecycle, from multi-object tracking.** This family fits our main failure.
- ByteTrack (Zhang et al., ECCV 2022): low-score detections can continue an existing track but never start one.
- SORT/DeepSORT: tentative and confirmed track states (min_hits, max_age). MOTR uses separate thresholds for entering and leaving.
- OC-SORT re-updates a track from its last real observation. BoT-SORT removes camera motion before linking.
- Animal trackers:
  - maDLC stitches tracklets with network flow.
  - DIPLOMAT runs Viterbi over the whole video.
  - SLEAP culls tracks to a target count and shifts instances with optical flow.
  - Anipose has a Viterbi filter.

**Video detection post-processing.**
- Seq-NMS (Han et al., 2016) links proposals into tubes and rescores each tube: ImageNet VID 44.9 to 51.4 mAP.
- REPP (Sabater et al., IROS 2020) learns the link score.
- A 2-state HMM with Viterbi decoding per tube is the principled offline form of hysteresis.

**Temporal fusion inside the model.**
- RVLD (ICCV 2023) and OMR (ECCV 2024), from video lane detection, warp the previous frame's output into the current frame and refine it there.
- CenterTrack trains with a simulated previous frame built from still images.
- PoseWarper (NeurIPS 2019), DCPose (CVPR 2021) and DSTA (CVPR 2024) aggregate features from neighbouring frames. They need labelled video, a full retrain and a fixed identity per keypoint.

**Training-time temporal losses and self-training.**
- Lightning Pose uses a hinged temporal-difference loss and a Pose-PCA loss. Its temporal loss correlates only weakly with pixel error (r ≈ 0.26).
- EKS-distill (Aharon et al., arXiv:2510.09903) distils smoothed pseudo-labels back into one network.
- SuperAnimal self-trains on each video. CC-SSL keeps a pseudo-label only if it passes consistency checks.
- All of these can lower their loss by dropping or freezing arms.

**Learned trajectory refiners and per-video adaptation.** SmoothNet, DeciWatch, STRIDE and long-term test-time adaptation need clean trajectories or one model per video. They do not fit our data.

**Validation.** None of these papers proves temporal accuracy without dense labels. They rely on proxies (jitter, ensemble variance, temporal loss) plus accuracy on labelled frames. We do the same, plus a synthetic pseudo-video with known ground truth.

## 2. Why H9 flickers (diagnosis)

**Resting star (sleepy_t04A, 600 frames, 1 s apart).** About 90% of link events, and 98% of count flicker, have one cause: a curve that stays put while its score crosses the keep threshold of 0.31.
- The score changes by a median of only 0.024 between frames.
- Each frame has 4.4 proposals within 0.1 of the threshold, which still gives 0.75 crossings per transition.
- These near-threshold curves are genuinely uncertain. On val, kept curves scoring 0.31–0.35 match a labelled arm 68% of the time.
- H9 is under-confident on about one real arm per frame: it averages 10.5 arms per frame, against 11.6 for D4 and 11.9 for YOLO.
- Most of the 236 split/merge events are not NMS duplicates. The blinking curve sits about 10 px from a kept arm, and D4 keeps 86% of these curves steadily, so they are mostly real neighbouring arms.
- Widening NMS removes flicker only by deleting real arms, at a cost of about 1 point of val F1.

**Righting juvenile (flip_i2, 160 frames, 0.5 s apart).**
- 68% of count flicker: the arm has no seed (proposal) in the other frame.
- 29% of count flicker: the score crosses the threshold.
- 19% of events: the tip slides along the arm.
- D4 and YOLO lose the same arms.
- Detector-crop jumps happen alongside events but do not cause them. Re-cutting the frames with smoothed crop boxes left the event rate unchanged.

About 60% of the tip's frame-to-frame movement is along the arm rather than sideways.

## 3. How we measured, and the limits

The labelled data has almost no consecutive frames (2 adjacent pairs in val), so temporal accuracy cannot be scored against labels directly.

**Accuracy guardrail: the pseudo-video.**
- Each of 160 val crops was turned into a 32-frame sequence: 80 "rest" sequences (1 s per frame) and 80 "move" sequences (0.5 s per frame, about 1° of rotation per frame).
- Nuisances were added: lighting drift, blur, noise, JPEG compression and occluders.
- The labels move with the image, so F1@8 and F1@4 are known on every frame.
- H9 scores 0.821 on it, against 0.822 on real val.
- A result counts only if the harness prints `ACCURACY ok`, meaning F1@8 and F1@4 did not fall by more than 0.005 with a CI excluding 0.

**Real clips.**
- The two approved clips plus 4 internal clips (flip_i3, flip_i9, sleepy_t04B, sleepy_t06C). The internal clips were never rendered.
- Metrics: |dn|, link events per 100 arm-frames, and tip residual after removing rigid motion.
- CIs come from a paired block bootstrap over time.

**Limits.**
1. **The true arm count is constant in the pseudo-video.** It rewards persistence and cannot see arms that really appear or leave, or a delay in accepting them. Evidence on that comes only from the verifiers' clip checks.
2. **The pseudo "move" regime is slow and rigid.** Two methods passed the guardrail and then misplaced or deleted arms on flip_i2: smooth_gap with smoothed alignment, and tube_hmm. One verifier added a stride test (2–3× faster motion), and I reused it for the combination.
3. **Folds are not shared.** The harness defined no fold-A/fold-B split, so each candidate made its own, and fold-B numbers are not comparable across candidates.
   - sleepy_t04A and flip_i2 were in every tuning objective, so their gains are partly in-sample.
   - The held-out checks are each candidate's fold B and the 4 internal clips.
4. **Re-running the network adds noise.** Running H9 at a different batch size changes kept arms on about 12% of resting frames (bf16 numerics). Methods that re-run the network carry that noise floor.

## 4. Results, every candidate

`*` means the paired 95% CI against H9 excludes 0. Pseudo-video numbers use all 160 sequences. The last column is the verifier's corrected verdict, not the candidate's own.

| method | runs | pseudo F1@8 / F1@4 | pseudo \|dn\| | pseudo split+merge per 100 | pseudo tip jitter (px) | sleepy_t04A \|dn\| / events | flip_i2 \|dn\| / events | harness (better/worse of 14) | verifier's corrected verdict |
|---|---|---|---|---|---|---|---|---|---|
| raw H9 | – | 0.821 / 0.636 | 0.530 | 3.48 | 1.67 | 0.553 / 6.47 | 0.223 / 15.9 | – | – |
| **combination: byte_hyst + RTS (raw ICP)** | offline, lag 6 frames | 0.823* / 0.636 | 0.275* | 1.85* | 1.32* | 0.304* / 3.43* | 0.146* / 14.5* | ok, 13/0 | Checked by me only (section 4a). No accuracy cost; inherits byte_hyst's ghost arms during flips. |
| byte_hyst | online | 0.823* / 0.637 | 0.275* | 1.87* | 1.72* (slightly worse) | 0.304* / 3.43* | 0.146* / 15.7 | ok, 12/0 | **Real.** No arm dropping, freezing or lag. Costs: an arm returning after a score dip is up to 3 frames late; it misses 0.7% of the true arms H9 found while recovering about 1.2%; it emits ghost curves from proposals scoring 0.13–0.26 during fast flips (flip_i2 359 s). The duplicate blink is not fixed. |
| learned_rescorer | online | 0.823 / 0.637 | 0.265* | 1.97* | 1.72* | 0.204* / 2.37* | 0.153* / 16.1 | ok, 11/0 | **Real stability, neutral accuracy.** The gain is mostly score smoothing plus hysteresis (classifier AUC 0.919 vs H9's own score 0.921). Recall drops 3 points on the first frame after every gap. On resting clips, 12–17% of new arms are accepted 3–5 frames late. It is trained on val pseudo-video, so val is no longer clean for it. |
| tube_hmm | offline | 0.824* / 0.638 | 0.060* | 0.52* | 1.74* | 0.092* / 1.21* | 0.210 / 14.1* | ok, 12/0 | **Real at rest; fails in fast motion.** Accuracy gain not significant on held-out data. Needs decision threshold 0.29 (a deviation from spec). On flip_i2 it deletes 3–4 correctly traced arms per frame (frames 62–65 and 128–130) and inserts misplaced filled-in arms. |
| ens_vote (H9+D4) | online, +D4 pass | 0.830* / 0.642 | 0.505 | 3.42 | 1.57* | 0.501 / 5.74 | 0.210 / 15.7 | ok, 2/0 | **Real accuracy gain, not a stability method.** Val F1@8 0.829 vs 0.822*; fold B +0.010 at both tolerances. Stable on 1 of 6 clips. Dup-blink is worse. Averaged geometry raises flip tip residual. About +50% latency. |
| ens_vote + byte_hyst | online, +D4 pass | 0.832* / 0.642 | 0.260* | 1.89* | 1.62 | 0.240* / 3.04* | 0.108* / 15.9 | ok, 10/0 | **The most accurate stable option.** About +0.01 F1 over byte_hyst on fold B. flip_i3 \|dn\| is worse (+0.038*). Ghost curves on edge-on frames. |
| warm_start | online, re-runs H9 | 0.824* / 0.634 | 0.418* | 2.56* | 1.58* | 0.406* / 4.52* | 0.197 / 15.1 | ok, 9/0 | **Modest; do not adopt.** The joint fusion in the spec made H9 much worse (\|dn\| 1.0–1.3): H9's one-to-one (o2o) score head splits the score between a prior copy and a fresh copy. The working variant is disguised hysteresis. It holds duplicates on (dup per 100 1.29→2.04*). It does not fix no-seed flip arms. byte_hyst dominates it. |
| smooth RTS, raw ICP | offline | 0.821 / 0.635 | 0.530 | 3.43* | 1.28* | 0.553 / 6.47 | 0.223 / 14.6* | ok, 5/0 | **The safe smoother.** No arm displaced on flip_i2. F1@4 flat at 1–3× speed. About half the jitter reduction of the smoothed-alignment version. |
| smooth One Euro | online | 0.821 / 0.635 | 0.530 | 3.45 | 1.28* | 0.553 / 6.47 | 0.223 / 15.9 | ok, 2/0 | **Real.** Small causal lag of about 0.5–0.75 px. Accuracy within noise. |
| smooth_gap (RTS on smoothed ICP + 2-frame gap fill) | offline | 0.825* / 0.636 | 0.265* | 1.94* | 0.94* | 0.272* / 2.92* | 0.261 / 15.0 | ok, 9/0 | **Rest only.** During righting it moves arms into open water, up to 91 px (flip_i2 frames 124–133). F1@4 −0.016* at 3× speed. Filled-in arms are 59% precise at 8 px. |
| selftrain_tc | online, no cost | 0.823 / 0.635 | 0.530 | 3.66 | 1.69 | 0.486* / 5.77* | 0.185* / 15.4 | ok, 3/0 | **Null.** The spec version pulls scores toward the threshold. The sharpened extension's gain disappears on the deployable inference path and against H9 at a matched arm count. Dup-blink worse. Do not ship. |

### 4a. Combination checks (mine)

The combination runs byte_hyst's verified config, then the verified raw-ICP RTS smoother config (W=6). Neither was re-tuned. The two parts do different jobs: byte_hyst decides which arms exist and never moves a curve; the smoother moves curves and never adds or removes an arm.

**Reproduction.** With the smoother off, the output reproduces byte_hyst exactly on every pseudo and clip number.

**Combination vs byte_hyst alone** (paired, pseudo-video):

| metric | difference [95% CI] |
|---|---|
| F1@8 | −0.0001 [−0.0011, +0.0009] |
| F1@4 | −0.0007 [−0.0028, +0.0014] |
| tip jitter | −0.40 px* |
| jumps per 100 | −0.21* |
| dup-blink per 100 | −0.11* |

- Arm counts are identical to byte_hyst by construction.
- Clip tip residual is lower than H9 by 0.9–1.6 source px on all 6 clips (all significant). byte_hyst alone had raised it slightly on 2 clips.

**Held-out pseudo sequences.** These are the 44 sequences that sit in neither component's tuning fold. Against H9:

| metric | difference [95% CI] |
|---|---|
| \|dn\| | −0.297* |
| events per 100 | −6.25* |
| tip jitter | −0.40 px* |
| F1@8 | +0.002 [−0.002, +0.006] |
| F1@4 | +0.001 [−0.003, +0.007] |

**Faster motion (move sequences at 1×, 2×, 3× stride).**
- Against byte_hyst alone, F1@8 and F1@4 differ by at most 0.001, and every CI covers 0.
- The worst result against H9 is F1@4 at 2×: −0.0027 [−0.0071, +0.0022].

**Displacement by the smoother.**
- The median move of an arm is 0.3–0.8 crop px.
- 2 of about 19,000 clip arms moved more than 8 px. The worst is 9.4 px on flip_i2 at 358.5 s, where the lower arm bends slightly off the body.
- No arm on the sleepy clips moved more than 4.7 px.

**Visual.** On flip_i2 at 359.0–359.5 s, the combination still shows byte_hyst's 3–4 ghost curves stacked on one arm. On sleepy_t04A it holds a steadier count, but the duplicate along the long upper-left arm remains.

**Arm counts** (combination vs H9):

| data | arms per frame | frac_at_mode | same count as previous frame |
|---|---|---|---|
| pseudo-video | 8.46 vs 8.40 | 0.733 vs 0.676 | 0.76 vs 0.60 |
| sleepy_t04A | 10.57 vs 10.54 | 0.208 vs 0.203 | 0.72 vs 0.53 |
| flip_i2 | 6.80 vs 6.70 | 0.862 vs 0.836 | 0.89 vs 0.84 |

No output frame is identical to the previous one, so nothing is frozen.

**Cost.**
- CPU only, unoptimised: about 20–40 ms per frame for byte_hyst plus 50–130 ms for the smoother. Most of the smoother's time is spent re-linking arms, which could instead reuse byte_hyst's links.
- The 6-frame window means a lag of 3 s on flip footage and 6 s on sleepy footage.

## 5. Recommendation

**Adopt now**
1. **Backcast or other offline use: the combination** (`combo/combo.py`). The predictor must export all 64 proposals' scores, control points and the NMS distance matrix. The harness DiagPredictor does this, but it runs eagerly, without CUDA graphs.
2. **Online or live use: byte_hyst alone**, optionally followed by One Euro smoothing.
3. **If a second network pass is affordable: ens_vote stacked under byte_hyst**, for about +0.01 F1. Use H9's geometry where tip steadiness matters.
4. **Two cheap, untested fixes for byte_hyst's verified costs:**
   - raise the low threshold tau_lo to about 0.2;
   - always emit a high-scoring match regardless of its smoothed score.

   Then rerun the harness and the stride check.

**Do not adopt**
- warm_start and selftrain_tc.
- smooth_gap with smoothed alignment or gap fill, except on resting footage.
- tube_hmm on moving animals, until it has a fast-motion guard.

**Try next (your item 1)**
- **tube_hmm with a fast-motion guard.** Never switch off an H9-kept arm whose tube is only 1–2 frames long, and skip filling in arms when ICP is unreliable. Pair it with the RTS smoother. At rest it would take |dn| from about 0.30 to about 0.09.
- **Duplicate copies along long arms.** Nothing fixed these; dup-blink stays at 0.8–1.3 per 100. Two options:
  - use Hydra's 8-channel arm-identity embedding to tell same-arm copies from neighbouring arms (needs a cache rebuild);
  - a containment rule over longer time windows.

**Training-time ideas (deferred)**
1. **CenterTrack-style refiner trained with a prior.** warm_start showed that injecting previous curves without training fails, because H9's o2o score head splits scores between copies. Training the refiner and score head on jittered, dropped and duplicated previous curves, simulated from still crops, is the only route found to the no-seed flip arms. Estimated at more than 8 GPU-hours.
2. **EKS-distill-style self-training.** Use the combination's tubes on unlabelled clips as pseudo-labels. Audit the provenance of those clips against the val and test animals first.
3. **Flip/rot90 test-time augmentation as an extra voter.** About 4× inference, and only worth it if voting is adopted.

**What would need labels (your item 3, out of scope for now)**
- Three questions cannot be answered without labels:
  - whether arms that appear or leave are accepted on time (verifiers saw 3–5 frame delays on some resting clips);
  - whether curves are correct during real righting articulation;
  - which blinking near-duplicates are real neighbouring arms.
- If any of these becomes decisive, a small labelling pass on 2–3 short flip stretches would settle it. It would be done jointly with the AI, with frames chosen by the uncertainty these methods already compute.
- Nothing above needed it.

## Files
All paths are under `$CAMPAIGN/ours_hc/temporal/`.
- **Figure:** `comparison.png`, made by `combo/make_figure.py` from `combo/figdata.json`. Split+merge CIs were recomputed with the harness's own bootstrap.
- **Videos:** made by `combo/render_final.py`.
  - `final_compare_sleepy_t04A.mp4`: 600 frames at 6 fps.
  - `final_compare_flip_i2.mp4`: 159 frames at 4 fps.
- **Combination:**
  - code: `combo/combo.py` and `combo/run_local.py`;
  - results: `combo/results/combo_byte_smooth/metrics.json`, `combo/results/combo_byte_smooth/folds_eval.json`, `combo/results/stride_check.json`;
  - paired log against byte_hyst: `combo/logs/compare_combo_vs_byte.log`;
  - contact sheets: `combo/viz/flip_i2_*.jpg`.
- **Per-candidate:** `cand_*/RESULT.md` and `cand_*/VERIFY.md`.
- **Harness doc bugs (no number affected):**
  - cached maps are 80×80, not the 64×64 the docs state;
  - `diagnose/classify.py` `sample_map` assumes the wrong stride.
## Addendum: independent check of the combination (2026-11-26, workflow wf_20885a7f-de4)

Three independent verifiers; files in `verify_combo/{repro_stats,degenerate,cheap_fixes}/`.

**Reproduces.** The predictions match byte for byte. All 1,290 harness numbers match. The tuning split did not leak.

**Corrections to sections 4 and 4a**
- **The flip-clip gains are trends, not significant.** Each flip clip has only 8 time blocks, which makes the percentile bootstrap too narrow. An exact paired sign-flip test gives p 0.06–0.70 for |dn| and events on flip_i2, flip_i3 and flip_i9. With that test the stability votes go from 13/0 to 8/0 of 14. Pseudo-video and the three sleepy clips stay at p ≤ 0.002. Tip residual stays significant on the flip clips (p 0.0078).
- **The smoother moves arms more than stated.** Section 4a measured each arm's distance to the nearest byte_hyst arm, which hides tip moves. Measured as the largest move from each arm's own unsmoothed curve:
  - 6.3% of clip arms move more than 4 px, 146 move more than 8 px, and the worst is 21.7 px (flip_i2, 362.5 s);
  - the moves tend to go off the arm tissue, not onto it.
- **On moving pseudo-video the smoother slightly worsens tip error against the known truth:** +0.013, +0.05 and +0.066 px at 1×, 2× and 3× stride. At rest it helps (−0.017 px).
- **byte_hyst accepts real new arms late on resting footage.** On sleepy_t04A, 30 of 48 arm onsets are accepted at least 1 frame late, and 5 are accepted more than 6 frames late or never. Late acceptance is almost absent on flip clips (1/116).
- **Ghost curves are rare.** They make up 1.9% of output arms, in 14% of frames. Most are real arms H9 dropped; 5 lie mostly off the body. The harmful ones are the stacked curves in the flip_i2 flips at 359 s.

**The two cheap fixes do not work.** Raising tau_lo to 0.2 does not remove the flip ghosts: the open-water curve scores 0.282. Always emitting a match scoring ≥ 0.31 removes all late returns, but gives back about 40% of the flicker gain. Being on time and being stable trade off directly, because the flicker is near-threshold arms. lo20_emit35 is the only middle ground.

**Revised recommendation**
- **byte_hyst (online)** as the arm-count stabiliser, for resting and moving footage, with the caveat about late acceptance on resting footage.
- **The RTS smoother** only on resting footage, or with a cap on how far it may move an arm (untested).
- Do not describe the combination as "no accuracy cost" on moving animals.
