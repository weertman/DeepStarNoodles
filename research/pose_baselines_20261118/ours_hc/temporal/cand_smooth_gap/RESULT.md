# smooth_gap: per-track geometry smoother with short-gap filling for H9

Folder: `ours_hc/temporal/cand_smooth_gap/` (all writes here; the harness was used read-only).
Date: 2026-11-26. Base model: raw H9, from the harness cache (`cache/h9`, with internals for the per-arm scores). No GPU and no training.

## Verdict

**The smoother helps, the gap filling is mixed, and the causal variant helps only a little.**

**Offline RTS smoother (`smooth_rts_W3`, no gap filling).**
- Pseudo-video tip-error jitter falls from 1.671 to 0.866 px (-0.805 px, CI [-0.890, -0.725]). Base-error jitter falls from 1.57 to about 0.52 px.
- Accuracy is unchanged: F1@8 -0.0002 [-0.0014, +0.0009] and F1@4 +0.0002 [-0.0026, +0.0030]. Recall is also unchanged (-0.0002).
- On all six clips, residual tip jitter falls by 42-60% (median) and 22-61% (p90), dlen p90 by 53-71%, and tip acceleration by 32-68%. All of these CIs exclude 0 except flip_i3 tip p90.
- Count flicker cannot change, because no arm is added or removed.

**Offline bridge-based gap filling (G = 2, `smooth_gap_rts_W3_G2`, the chosen configuration).**
- On the pseudo-video, \|dn\| halves (0.530 to 0.265) and events per 100 arm-frames fall from 9.01 to 4.20.
- F1@8 rises by +0.0043 [+0.0018, +0.0074], recall by +0.015 and precision by -0.010. F1@4 is flat (+0.0002).
- The three sleepy clips get much steadier: \|dn\| -0.23 to -0.28 and events -3.5 to -6.2 per 100, all CIs excluding 0.
- On the three flip clips, \|dn\| does not improve (CIs cover 0), and split+merge events rise.
- Gap-filled arms are only 59% precise at 8 px (31% at 4 px), against 90% for ordinary arms. They help F1 only because they recover more missed arms than they add false ones.

**Causal One Euro.** It reaches about half the jitter reduction: pseudo tip jitter -0.389 px and clip tip median -15 to -24%, with accuracy flat. Causal gap filling (coasting) hurts the flip clips and F1@4, so it was rejected.

**Main finding beyond the spec.** Most of the remaining jitter came from noise in the pairwise ICP transforms, not from the arms themselves. At rest, the frame-to-frame ICP error is a median 0.9 crop px and a p90 of 3 px at 150 px radius (`diag_icp.py`). Smoothing the ICP increments before composing them took pseudo tip jitter from 1.34 to 0.92 px.

**Lag on real righting cannot be ruled out.**
- The relative tip-jitter reduction is about the same on flip and sleepy (sleepy/flip ratio 1.17), not clearly larger at rest.
- The pseudo move regime shows no accuracy loss: F1@4 -0.0024 [-0.0072, +0.0025]. But that regime's motion is slow, so it is a weak test of articulation.

## Implementation (`cand.py`, entry `process(frames, ctx, **cfg)`; batch driver `runlib.py`)

The six stages below follow the spec, except where marked "deviation" (all collected under Deviations).

1. **Orient.**
   - Each kept arm is oriented base to tip: the base is the end nearer the centroid of the frame's kept curves.
   - H9's own output is already base-first by this rule for 99.07% of the 62,050 cached arms (scratch check over the harness h9 cache, pseudo + clips).
   - The centroid rule flipped 0.6% of pseudo arms and 1.7% of clip arms. sleepy_t04B alone accounts for 286 of the 323 clip flips (6% of its arms).
   - A link-consistency pass then flips a linked arm whose crossed endpoints fit better: 207 flips on pseudo, 125 on clips (`logs/prep_log_bj1.json`).
2. **Link.**
   - Consecutive frames are linked with the temporal_baseline linker: ICP, then Hungarian on symmetric Chamfer with a 16 crop px gate, then two rigid refits. No linking crosses a detection-time gap.
   - The pairwise rigid transforms are kept.
   - A track is broken when a linked tip jumps by more than 16 crop px (the spec's cost-spike break). This happened 475 times on pseudo and 584 on clips.
3. **State.** Per track and frame: the base b, the arc length L, and K = 8 chord tangent angles. The angles are unwrapped along the arm, and across time against the observation at t.
4. **Frame-local body coordinates.** For each target frame t, the observations in t-W..t+W are mapped into frame t's source px by composing the pairwise transforms, and the angles are rotated by the composed rotation.
   - **Deviation:** in the chosen configuration, the pairwise ICP increments (rotation, and displacement of the crop centre) are first smoothed with a local-level RTS, log10 q/r = 0 per second (`xform=smooth_inc`).
   - The causal variant uses the forward filter only (`filter_inc`).
   - The spec-faithful raw-ICP composition is reported as `smooth_rts_specICP`.
5. **Smoothers.**
   - **RTS:** a local-level forward Kalman filter plus backward RTS pass over the window, per dimension group. The process variance is 10^lq_group·dt. The measurement variance is 1 / max(score, 0.05)^gamma, where score is the H9 proposal score of that arm. Missing frames get no update.
   - **One Euro:** causal. The state and its derivative are warped by the filtered increments each step. The derivative magnitudes in the beta term are in crop px/s for base and L and in deg/s for the angles (unit choice is mine). dcutoff is 1 Hz.
   - **SG:** polyorder 2 over the observed frames of a centred window.
6. **Reconstruction.**
   - **Deviation:** the default is `delta`: the observed polyline plus decode(smoothed) minus decode(observed).
   - The spec's `direct` reconstruction (integrating the smoothed angles from the base) loses accuracy even with no smoothing: F1@4 -0.0105 at K = 8, -0.0029 at K = 16 and -0.0011 at K = 32 on fold A (sweep #2, #4, #5). It therefore cannot pass the guardrail.
   - The `tiphalf` option was also tested (#55).
7. **Gap filling.** For gaps of G ≤ 2 frames, track ends are bridged to track starts g+1 frames later.
   - The bridge uses Hungarian matching on Chamfer after the composed transform, with a 16 crop px gate.
   - The decision uses only frames up to t+g+1, so it is causal.
   - Offline: the bridged gap frames get the RTS interpolation.
   - Causal: every track coasts for up to G frames on its last filtered state, warped by the motion, whether or not it returns.
   - A filled arm is dropped when it lies within 6 crop px (Chamfer) of an observed arm.
   - There was no byte_hyst or tube_hmm output in `temporal/` when this ran. The existence layer is therefore the bridge itself, for offline runs.
8. **Output.** Per frame, `{'arms', 'ids'}` in crop px. The ids are track ids, which enables the harness `idsw_own` metric.
   - The batch driver's outputs are identical to `process()` run through the harness API (checked on flip_i2: 0 count mismatches, max difference 0.005 px from rounding).

## Selection protocol (no silent selection)

- **Folds.** Pseudo sequences are split by `sha1(split_group_id)` parity into fold A (78 sequences: 42 rest, 36 move) and fold B (82 sequences).
- **Rule.** Choose the configuration with the minimum fold-A pseudo tip-error jitter, subject to fold-A ΔF1@4 ≥ -0.002 and ΔF1@8 ≥ -0.002 against H9. The F1@8 condition is my addition.
- **Gap layer.** On the chosen smoother, choose the G with the minimum pseudo \|dn\|, subject to the same guardrail.
- **Logging.** Every configuration is logged with fold-A, fold-B and all-pseudo metrics plus all six clips (`logs/sweep.jsonl`; table below).
- **Picks:**
  - **Smoother:** #70, RTS with W = 3, gamma = 1, log10 q/r (base, L, theta) = (0, 0, 0), and smoothed increments with lq_inc = 0. Fold-A tip jitter is 0.891 (H9 fold A: 1.724), with ΔF1@4 +0.0011 and ΔF1@8 -0.0005. On fold B: tip jitter 0.843, ΔF1@4 -0.0006.
  - **Gap layer:** G = 2 (#74). Fold-A ΔF1@8 +0.0035, ΔF1@4 +0.0014, \|dn\| 0.265.
  - **Causal pick:** #59, One Euro with mincutoff 0.6 and beta 0. Fold-A tip jitter 1.331. #56 (mincutoff 0.3) reaches 1.215 but fails the F1@4 guardrail (-0.0025).
  - **Spec-faithful raw-ICP pick:** #38 (base 0, L 0.5, theta 0, W = 6, gamma 0). Fold-A tip jitter 1.341. This was a near-tie with #28, at 1.342.

## Final evaluation (harness `evaluate.py`, unchanged, `--ref h9`)

### Pseudo-video (160 seq x 32 frames), method - H9 with paired cluster-bootstrap 95% CI (* = excludes 0)

| method | F1@8 | dF1@8 | F1@4 | dF1@4 | R@8 | dR@8 | P@8 | \|dn\| | d\|dn\| | events/100 | d events | tip-err jitter px | d tip jitter | det-flicker | dup-blink | idsw_own |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H9 raw | 0.8210 | | 0.6359 | | 0.7543 | | 0.9007 | 0.530 | | 9.01 | | 1.671 | | 5.84 | 0.94 | |
| smooth_gap_rts_W3_G2 | 0.8253 | +0.0043 [+0.0018, +0.0074]* | 0.6361 | +0.0002 [-0.0034, +0.0040] | 0.7690 | +0.0147 [+0.0114, +0.0188]* | 0.8906 | 0.265 | -0.266 [-0.306, -0.230]* | 4.20 | -4.80 [-6.19, -3.81]* | 0.936 | -0.735 [-0.820, -0.652]* | 2.48 | 0.87 | 1.26 |
| smooth_rts_W3 | 0.8208 | -0.0002 [-0.0014, +0.0009] | 0.6361 | +0.0002 [-0.0026, +0.0030] | 0.7541 | -0.0002 [-0.0013, +0.0008] | 0.9005 | 0.530 | +0.000 [+0.000, +0.000] | 8.88 | -0.13 [-0.28, +0.03] | 0.866 | -0.805 [-0.890, -0.725]* | 4.92 | 0.91 | 1.34 |
| smooth_oneeuro_causal | 0.8205 | -0.0005 [-0.0013, +0.0003] | 0.6352 | -0.0007 [-0.0024, +0.0010] | 0.7538 | -0.0004 [-0.0012, +0.0003] | 0.9002 | 0.530 | +0.000 [+0.000, +0.000] | 8.98 | -0.02 [-0.10, +0.05] | 1.282 | -0.389 [-0.434, -0.345]* | 5.48 | 0.94 | 1.42 |
| smooth_rts_specICP | 0.8208 | -0.0002 [-0.0011, +0.0007] | 0.6348 | -0.0011 [-0.0030, +0.0008] | 0.7541 | -0.0002 [-0.0010, +0.0006] | 0.9005 | 0.530 | +0.000 [+0.000, +0.000] | 8.85 | -0.15 [-0.24, -0.08]* | 1.281 | -0.390 [-0.461, -0.310]* | 5.52 | 0.94 | 1.43 |

By regime (rest / move): F1@8, F1@4, |dn|, events/100, tip-err jitter, base-err jitter

| method | rest F1@8 | rest F1@4 | rest \|dn\| | rest ev | rest tipjit | rest basejit | move F1@8 | move F1@4 | move \|dn\| | move ev | move tipjit | move basejit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h9 | 0.8398 | 0.6651 | 0.482 | 7.75 | 1.401 | 1.432 | 0.8007 | 0.6044 | 0.581 | 10.41 | 1.982 | 1.729 |
| smooth_gap_rts_W3_G2 | 0.8439 | 0.6672 | 0.227 | 3.44 | 0.765 | 0.505 | 0.8054 | 0.6026 | 0.304 | 5.04 | 1.131 | 0.557 |
| smooth_rts_W3 | 0.8405 | 0.6676 | 0.482 | 7.56 | 0.688 | 0.502 | 0.7996 | 0.6020 | 0.581 | 10.35 | 1.071 | 0.546 |
| smooth_oneeuro_causal | 0.8400 | 0.6639 | 0.482 | 7.75 | 1.155 | 1.149 | 0.7995 | 0.6041 | 0.581 | 10.36 | 1.428 | 1.208 |
| smooth_rts_specICP | 0.8400 | 0.6643 | 0.482 | 7.61 | 1.073 | 0.986 | 0.8001 | 0.6031 | 0.581 | 10.23 | 1.520 | 1.222 |

Regime CIs (method - H9): dF1@4 rest / move, d tip jitter rest / move

- smooth_gap_rts_W3_G2: dF1@8 rest +0.0041 [+0.0016, +0.0076]*, move +0.0046 [+0.0006, +0.0092]*; dF1@4 rest +0.0021 [-0.0014, +0.0060], move -0.0018 [-0.0081, +0.0049]; tip jitter rest -0.636 [-0.739, -0.529]*, move -0.852 [-1.000, -0.724]*; |dn| rest -0.255 [-0.309, -0.205]*, move -0.277 [-0.326, -0.230]*
- smooth_rts_W3: dF1@8 rest +0.0007 [-0.0004, +0.0020], move -0.0011 [-0.0036, +0.0008]; dF1@4 rest +0.0025 [-0.0004, +0.0055], move -0.0024 [-0.0072, +0.0025]; tip jitter rest -0.712 [-0.806, -0.620]*, move -0.912 [-1.062, -0.781]*; |dn| rest +0.000 [+0.000, +0.000], move +0.000 [+0.000, +0.000]
- smooth_oneeuro_causal: dF1@8 rest +0.0002 [-0.0002, +0.0008], move -0.0012 [-0.0031, +0.0003]; dF1@4 rest -0.0012 [-0.0033, +0.0007], move -0.0003 [-0.0032, +0.0026]; tip jitter rest -0.246 [-0.289, -0.194]*, move -0.554 [-0.631, -0.485]*; |dn| rest +0.000 [+0.000, +0.000], move +0.000 [+0.000, +0.000]
- smooth_rts_specICP: dF1@8 rest +0.0002 [-0.0006, +0.0012], move -0.0007 [-0.0026, +0.0010]; dF1@4 rest -0.0008 [-0.0033, +0.0017], move -0.0013 [-0.0044, +0.0018]; tip jitter rest -0.328 [-0.400, -0.241]*, move -0.463 [-0.570, -0.341]*; |dn| rest +0.000 [+0.000, +0.000], move +0.000 [+0.000, +0.000]

### Real clips (harness linker), method value and method - H9 with block-bootstrap 95% CI


**smooth_gap_rts_W3_G2**

| clip | \|dn\| (H9) | d\|dn\| | events/100 (H9) | d events | split+merge (H9) | appear+vanish (H9) | jump (H9) | d jump | res tip src px (H9) | d tip | res base (H9) | count mean (H9) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flip_i2 | 0.261 (0.223) | +0.038 [-0.072, +0.138] | 14.97 (15.88) | -0.91 [-3.80, +3.15] | 1.02 (0.10) | 5.95 (4.37) | 8.00 (11.41) | -3.42 [-4.65, -2.21]* | 3.50 (5.76) | -2.25 [-2.67, -1.85]* | 0.91 (1.02) | 6.86 (6.70) |
| flip_i3_R1W1 | 0.283 (0.270) | +0.013 [-0.100, +0.127] | 16.49 (18.53) | -2.03 [-4.70, -0.03]* | 2.16 (0.83) | 4.24 (4.82) | 10.09 (12.88) | -2.78 [-4.03, -1.60]* | 4.61 (6.31) | -1.71 [-1.92, -1.48]* | 1.24 (1.17) | 6.98 (6.79) |
| flip_i9_R3W1 | 0.201 (0.327) | -0.126 [-0.300, +0.025] | 9.71 (11.34) | -1.63 [-4.44, +0.70] | 0.73 (1.32) | 2.99 (3.64) | 5.99 (6.37) | -0.39 [-1.19, +0.21] | 3.75 (6.11) | -2.36 [-2.79, -1.93]* | 1.10 (1.34) | 7.77 (7.59) |
| sleepy_t04A | 0.272 (0.553) | -0.280 [-0.320, -0.238]* | 2.92 (6.47) | -3.55 [-4.05, -3.05]* | 2.03 (3.77) | 0.65 (2.23) | 0.23 (0.46) | -0.23 [-0.38, -0.10]* | 1.05 (2.12) | -1.07 [-1.17, -0.97]* | 0.27 (1.00) | 10.76 (10.54) |
| sleepy_t04B | 0.486 (0.720) | -0.234 [-0.278, -0.187]* | 8.65 (14.19) | -5.54 [-6.60, -4.43]* | 6.33 (9.84) | 0.02 (0.02) | 2.29 (4.33) | -2.03 [-2.76, -1.32]* | 2.92 (5.11) | -2.19 [-2.51, -1.85]* | 0.35 (1.19) | 8.22 (7.94) |
| sleepy_t06C | 0.395 (0.653) | -0.258 [-0.335, -0.197]* | 7.43 (13.67) | -6.23 [-8.18, -4.76]* | 5.36 (9.40) | 0.17 (0.31) | 1.90 (3.96) | -2.06 [-2.68, -1.47]* | 3.11 (5.44) | -2.33 [-2.59, -2.07]* | 0.51 (1.29) | 7.93 (7.66) |

**smooth_rts_W3**

| clip | \|dn\| (H9) | d\|dn\| | events/100 (H9) | d events | split+merge (H9) | appear+vanish (H9) | jump (H9) | d jump | res tip src px (H9) | d tip | res base (H9) | count mean (H9) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flip_i2 | 0.223 (0.223) | +0.000 [+0.000, +0.000] | 14.74 (15.88) | -1.14 [-2.50, +0.29] | 0.10 (0.10) | 4.56 (4.37) | 10.08 (11.41) | -1.33 [-2.81, +0.28] | 3.80 (5.76) | -1.96 [-2.49, -1.52]* | 0.95 (1.02) | 6.70 (6.70) |
| flip_i3_R1W1 | 0.270 (0.270) | +0.000 [+0.000, +0.000] | 17.97 (18.53) | -0.56 [-1.82, +0.72] | 1.02 (0.83) | 4.82 (4.82) | 12.14 (12.88) | -0.74 [-1.54, +0.09] | 4.56 (6.31) | -1.75 [-2.00, -1.53]* | 1.00 (1.17) | 6.79 (6.79) |
| flip_i9_R3W1 | 0.327 (0.327) | +0.000 [+0.000, +0.000] | 11.84 (11.34) | +0.50 [-0.44, +1.88] | 1.08 (1.32) | 4.72 (3.64) | 6.04 (6.37) | -0.33 [-0.59, -0.08]* | 3.81 (6.11) | -2.31 [-2.84, -1.79]* | 0.99 (1.34) | 7.59 (7.59) |
| sleepy_t04A | 0.553 (0.553) | +0.000 [+0.000, +0.000] | 6.43 (6.47) | -0.03 [-0.08, +0.00] | 3.64 (3.77) | 2.36 (2.23) | 0.43 (0.46) | -0.03 [-0.08, +0.00] | 0.94 (2.12) | -1.18 [-1.25, -1.11]* | 0.27 (1.00) | 10.54 (10.54) |
| sleepy_t04B | 0.720 (0.720) | +0.000 [+0.000, +0.000] | 13.72 (14.19) | -0.46 [-0.74, -0.23]* | 9.84 (9.84) | 0.02 (0.02) | 3.87 (4.33) | -0.46 [-0.74, -0.23]* | 3.12 (5.11) | -1.99 [-2.25, -1.71]* | 0.37 (1.19) | 7.94 (7.94) |
| sleepy_t06C | 0.653 (0.653) | +0.000 [+0.000, +0.000] | 12.64 (13.67) | -1.03 [-1.38, -0.68]* | 9.32 (9.40) | 0.31 (0.31) | 3.02 (3.96) | -0.94 [-1.28, -0.61]* | 3.09 (5.44) | -2.35 [-2.57, -2.12]* | 0.52 (1.29) | 7.66 (7.66) |

**smooth_oneeuro_causal**

| clip | \|dn\| (H9) | d\|dn\| | events/100 (H9) | d events | split+merge (H9) | appear+vanish (H9) | jump (H9) | d jump | res tip src px (H9) | d tip | res base (H9) | count mean (H9) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flip_i2 | 0.223 (0.223) | +0.000 [+0.000, +0.000] | 15.88 (15.88) | +0.00 [-0.92, +0.88] | 0.19 (0.10) | 4.28 (4.37) | 11.41 (11.41) | +0.00 [-0.92, +0.88] | 5.01 (5.76) | -0.74 [-1.05, -0.44]* | 1.07 (1.02) | 6.70 (6.70) |
| flip_i3_R1W1 | 0.270 (0.270) | +0.000 [+0.000, +0.000] | 17.60 (18.53) | -0.93 [-1.34, -0.46]* | 0.83 (0.83) | 4.82 (4.82) | 11.95 (12.88) | -0.93 [-1.56, -0.27]* | 5.52 (6.31) | -0.79 [-0.95, -0.57]* | 1.15 (1.17) | 6.79 (6.79) |
| flip_i9_R3W1 | 0.327 (0.327) | +0.000 [+0.000, +0.000] | 11.75 (11.34) | +0.41 [-0.34, +1.63] | 1.32 (1.32) | 3.81 (3.64) | 6.62 (6.37) | +0.25 [-0.34, +1.13] | 5.36 (6.11) | -0.75 [-1.05, -0.39]* | 1.26 (1.34) | 7.59 (7.59) |
| sleepy_t04A | 0.553 (0.553) | +0.000 [+0.000, +0.000] | 6.47 (6.47) | +0.00 [+0.00, +0.00] | 3.80 (3.77) | 2.20 (2.23) | 0.46 (0.46) | +0.00 [+0.00, +0.00] | 1.68 (2.12) | -0.44 [-0.46, -0.41]* | 0.75 (1.00) | 10.54 (10.54) |
| sleepy_t04B | 0.720 (0.720) | +0.000 [+0.000, +0.000] | 14.16 (14.19) | -0.02 [-0.19, +0.15] | 9.75 (9.84) | 0.02 (0.02) | 4.39 (4.33) | +0.06 [-0.15, +0.28] | 4.76 (5.11) | -0.35 [-0.62, -0.06]* | 0.95 (1.19) | 7.94 (7.94) |
| sleepy_t06C | 0.653 (0.653) | +0.000 [+0.000, +0.000] | 13.30 (13.67) | -0.37 [-0.58, -0.20]* | 9.40 (9.40) | 0.31 (0.31) | 3.59 (3.96) | -0.37 [-0.58, -0.20]* | 4.61 (5.44) | -0.83 [-0.92, -0.74]* | 1.03 (1.29) | 7.66 (7.66) |

**smooth_rts_specICP**

| clip | \|dn\| (H9) | d\|dn\| | events/100 (H9) | d events | split+merge (H9) | appear+vanish (H9) | jump (H9) | d jump | res tip src px (H9) | d tip | res base (H9) | count mean (H9) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flip_i2 | 0.223 (0.223) | +0.000 [+0.000, +0.000] | 14.65 (15.88) | -1.24 [-1.89, -0.57]* | 0.10 (0.10) | 4.37 (4.37) | 10.18 (11.41) | -1.24 [-1.89, -0.57]* | 4.23 (5.76) | -1.52 [-1.98, -1.12]* | 0.65 (1.02) | 6.70 (6.70) |
| flip_i3_R1W1 | 0.270 (0.270) | +0.000 [+0.000, +0.000] | 17.51 (18.53) | -1.02 [-1.99, -0.09]* | 0.83 (0.83) | 4.82 (4.82) | 11.86 (12.88) | -1.02 [-1.99, -0.09]* | 4.65 (6.31) | -1.66 [-2.01, -1.38]* | 0.61 (1.17) | 6.79 (6.79) |
| flip_i9_R3W1 | 0.327 (0.327) | +0.000 [+0.000, +0.000] | 12.25 (11.34) | +0.91 [-0.56, +3.30] | 1.08 (1.32) | 4.06 (3.64) | 7.12 (6.37) | +0.75 [-0.56, +2.80] | 4.37 (6.11) | -1.74 [-2.07, -1.43]* | 0.74 (1.34) | 7.59 (7.59) |
| sleepy_t04A | 0.553 (0.553) | +0.000 [+0.000, +0.000] | 6.47 (6.47) | +0.00 [+0.00, +0.00] | 3.68 (3.77) | 2.33 (2.23) | 0.46 (0.46) | +0.00 [+0.00, +0.00] | 1.25 (2.12) | -0.88 [-0.93, -0.82]* | 0.36 (1.00) | 10.54 (10.54) |
| sleepy_t04B | 0.720 (0.720) | +0.000 [+0.000, +0.000] | 13.91 (14.19) | -0.27 [-0.46, -0.11]* | 9.84 (9.84) | 0.02 (0.02) | 4.06 (4.33) | -0.27 [-0.46, -0.11]* | 3.75 (5.11) | -1.36 [-1.54, -1.17]* | 0.50 (1.19) | 7.94 (7.94) |
| sleepy_t06C | 0.653 (0.653) | +0.000 [+0.000, +0.000] | 12.92 (13.67) | -0.74 [-1.07, -0.45]* | 9.36 (9.40) | 0.31 (0.31) | 3.26 (3.96) | -0.70 [-1.00, -0.43]* | 3.65 (5.44) | -1.78 [-1.97, -1.60]* | 0.62 (1.29) | 7.66 (7.66) |

### Extra clip jitter (own ICP linker on the output, src px; block bootstrap 500 resamples)


**smooth_gap_rts_W3_G2**

| clip | tip median (H9) | rel | tip p90 (H9) | rel | dlen p90 (H9) | rel | tip accel mean (H9) | rel |
|---|---|---|---|---|---|---|---|---|---|
| flip_i2 | 1.69 (3.21) | -47% [-1.88, -1.25]* | 6.36 (13.13) | -52% [-8.30, -4.95]* | 2.82 (7.50) | -62% [-5.60, -3.90]* | 3.13 (7.14) | -56% [-4.74, -3.23]* |
| flip_i3_R1W1 | 2.15 (4.01) | -46% [-2.02, -1.71]* | 11.18 (13.93) | -20% [-5.13, -1.27]* | 5.00 (8.11) | -38% [-4.02, -1.71]* | 5.26 (7.58) | -31% [-3.10, -1.53]* |
| flip_i9_R3W1 | 2.23 (3.86) | -42% [-2.03, -1.39]* | 6.93 (13.05) | -47% [-6.75, -4.87]* | 3.25 (7.41) | -56% [-5.77, -3.04]* | 3.04 (6.41) | -52% [-4.02, -2.84]* |
| sleepy_t04A | 0.64 (1.55) | -59% [-0.98, -0.84]* | 1.92 (3.89) | -51% [-2.12, -1.78]* | 1.17 (3.38) | -65% [-2.39, -2.02]* | 1.27 (3.34) | -62% [-2.25, -1.87]* |
| sleepy_t04B | 1.05 (2.19) | -52% [-1.26, -1.03]* | 4.77 (10.33) | -54% [-7.50, -3.73]* | 2.80 (9.41) | -70% [-8.64, -5.64]* | 4.28 (8.40) | -49% [-4.69, -3.53]* |
| sleepy_t06C | 2.11 (4.04) | -48% [-2.16, -1.69]* | 5.98 (10.19) | -41% [-4.85, -3.52]* | 3.42 (8.03) | -57% [-4.94, -4.31]* | 3.38 (7.89) | -57% [-4.95, -4.10]* |

sleepy/flip ratio of relative tip-median reduction: -0.529 / -0.453 = 1.17

pseudo gap-filled arms: {'n': 1335, 'tp8': 791, 'tp4': 420, 'rest_n': 612, 'rest_tp8': 359, 'move_n': 723, 'move_tp8': 432, 'prec8': 0.5925093632958801, 'prec4': 0.3146067415730337}

forward vs time-reversed: pseudo: |dn| 0.012, Chamfer mean 0.093 p90 0.110; flip_i2: |dn| 0.094, Chamfer mean 0.558 p90 1.332; sleepy_t04A: |dn| 0.000, Chamfer mean 0.001 p90 0.001; flip_i3_R1W1: |dn| 0.131, Chamfer mean 0.851 p90 2.053; flip_i9_R3W1: |dn| 0.056, Chamfer mean 0.598 p90 1.030; sleepy_t04B: |dn| 0.007, Chamfer mean 0.022 p90 0.001; sleepy_t06C: |dn| 0.013, Chamfer mean 0.094 p90 0.097

harness: `smooth_gap_rts_W3_G2 | pseudo F1@8 0.8253 F1@4 0.6361 (f0 0.8180) |dn| 0.265 ev/100 4.20 detflk 2.48 dupblk 0.87 tipjit 0.94 | clips flip_i2 |dn| 0.261 ev 14.97; sleepy_t04A |dn| 0.272 ev 2.92; flip_i3_R1W1 |dn| 0.283 ev 16.49; flip_i9_R3W1 |dn| 0.201 ev 9.71; sleepy_t04B |dn| 0.486 ev 8.65; sleepy_t06C |dn| 0.395 ev 7.43 | ACCURACY ok STABILITY better (9 sig better / 0 sig worse of 14 vs h9)`

**smooth_rts_W3**

| clip | tip median (H9) | rel | tip p90 (H9) | rel | dlen p90 (H9) | rel | tip accel mean (H9) | rel |
|---|---|---|---|---|---|---|---|---|---|
| flip_i2 | 1.62 (3.21) | -49% [-1.99, -1.27]* | 6.46 (13.13) | -51% [-7.38, -5.03]* | 2.80 (7.50) | -63% [-5.70, -3.88]* | 3.71 (7.14) | -48% [-4.11, -2.86]* |
| flip_i3_R1W1 | 2.02 (4.01) | -50% [-2.21, -1.82]* | 10.80 (13.93) | -22% [-6.29, +1.47] | 3.82 (8.11) | -53% [-5.00, -2.91]* | 5.18 (7.58) | -32% [-3.21, -1.61]* |
| flip_i9_R3W1 | 2.14 (3.86) | -44% [-2.13, -1.51]* | 6.13 (13.05) | -53% [-7.57, -5.33]* | 3.08 (7.41) | -58% [-6.03, -3.11]* | 3.06 (6.41) | -52% [-4.12, -2.65]* |
| sleepy_t04A | 0.61 (1.55) | -60% [-1.01, -0.86]* | 1.72 (3.89) | -56% [-2.29, -1.99]* | 1.15 (3.38) | -66% [-2.41, -2.04]* | 1.08 (3.34) | -68% [-2.40, -2.13]* |
| sleepy_t04B | 0.99 (2.19) | -55% [-1.32, -1.09]* | 4.04 (10.33) | -61% [-8.24, -4.57]* | 2.76 (9.41) | -71% [-8.62, -5.66]* | 4.80 (8.40) | -43% [-4.05, -3.16]* |
| sleepy_t06C | 1.94 (4.04) | -52% [-2.29, -1.90]* | 5.23 (10.19) | -49% [-5.72, -4.35]* | 3.11 (8.03) | -61% [-5.28, -4.70]* | 3.54 (7.89) | -55% [-4.78, -3.94]* |

sleepy/flip ratio of relative tip-median reduction: -0.557 / -0.478 = 1.17

forward vs time-reversed: pseudo: |dn| 0.000, Chamfer mean 0.082 p90 0.102; flip_i2: |dn| 0.000, Chamfer mean 0.454 p90 1.097; sleepy_t04A: |dn| 0.000, Chamfer mean 0.000 p90 0.001; flip_i3_R1W1: |dn| 0.000, Chamfer mean 0.689 p90 1.401; flip_i9_R3W1: |dn| 0.000, Chamfer mean 0.466 p90 0.908; sleepy_t04B: |dn| 0.000, Chamfer mean 0.015 p90 0.001; sleepy_t06C: |dn| 0.000, Chamfer mean 0.083 p90 0.091

harness: `smooth_rts_W3 | pseudo F1@8 0.8208 F1@4 0.6361 (f0 0.8180) |dn| 0.530 ev/100 8.88 detflk 4.92 dupblk 0.91 tipjit 0.87 | clips flip_i2 |dn| 0.223 ev 14.74; sleepy_t04A |dn| 0.553 ev 6.43; flip_i3_R1W1 |dn| 0.270 ev 17.97; flip_i9_R3W1 |dn| 0.327 ev 11.84; sleepy_t04B |dn| 0.720 ev 13.72; sleepy_t06C |dn| 0.653 ev 12.64 | ACCURACY ok STABILITY better (2 sig better / 0 sig worse of 14 vs h9)`

**smooth_oneeuro_causal**

| clip | tip median (H9) | rel | tip p90 (H9) | rel | dlen p90 (H9) | rel | tip accel mean (H9) | rel |
|---|---|---|---|---|---|---|---|---|---|
| flip_i2 | 2.44 (3.21) | -24% [-1.00, -0.58]* | 10.25 (13.13) | -22% [-3.34, +0.85] | 5.52 (7.50) | -26% [-2.74, -1.49]* | 5.46 (7.14) | -23% [-2.21, -1.28]* |
| flip_i3_R1W1 | 3.16 (4.01) | -21% [-1.04, -0.66]* | 12.92 (13.93) | -7% [-3.07, +0.64] | 6.41 (8.11) | -21% [-2.13, -0.98]* | 6.35 (7.58) | -16% [-1.62, -0.76]* |
| flip_i9_R3W1 | 3.23 (3.86) | -16% [-0.91, -0.49]* | 9.72 (13.05) | -25% [-3.56, -2.37]* | 5.69 (7.41) | -23% [-2.63, -1.30]* | 5.04 (6.41) | -21% [-1.81, -0.89]* |
| sleepy_t04A | 1.22 (1.55) | -21% [-0.35, -0.30]* | 3.03 (3.89) | -22% [-0.92, -0.73]* | 2.60 (3.38) | -23% [-0.86, -0.69]* | 2.44 (3.34) | -27% [-0.96, -0.85]* |
| sleepy_t04B | 1.86 (2.19) | -15% [-0.41, -0.26]* | 9.95 (10.33) | -4% [-1.91, +0.87] | 7.79 (9.41) | -17% [-2.59, -0.93]* | 7.51 (8.40) | -11% [-1.31, -0.43]* |
| sleepy_t06C | 3.29 (4.04) | -19% [-0.83, -0.64]* | 8.32 (10.19) | -18% [-2.16, -1.51]* | 6.38 (8.03) | -21% [-1.85, -1.48]* | 6.21 (7.89) | -21% [-1.84, -1.52]* |

sleepy/flip ratio of relative tip-median reduction: -0.181 / -0.205 = 0.88

harness: `smooth_oneeuro_causal | pseudo F1@8 0.8205 F1@4 0.6352 (f0 0.8193) |dn| 0.530 ev/100 8.98 detflk 5.48 dupblk 0.94 tipjit 1.28 | clips flip_i2 |dn| 0.223 ev 15.88; sleepy_t04A |dn| 0.553 ev 6.47; flip_i3_R1W1 |dn| 0.270 ev 17.60; flip_i9_R3W1 |dn| 0.327 ev 11.75; sleepy_t04B |dn| 0.720 ev 14.16; sleepy_t06C |dn| 0.653 ev 13.30 | ACCURACY ok STABILITY better (2 sig better / 0 sig worse of 14 vs h9)`

**smooth_rts_specICP**

| clip | tip median (H9) | rel | tip p90 (H9) | rel | dlen p90 (H9) | rel | tip accel mean (H9) | rel |
|---|---|---|---|---|---|---|---|---|---|
| flip_i2 | 1.92 (3.21) | -40% [-1.60, -1.07]* | 6.84 (13.13) | -48% [-6.86, -1.65]* | 4.47 (7.50) | -40% [-3.92, -2.57]* | 4.54 (7.14) | -36% [-3.10, -2.20]* |
| flip_i3_R1W1 | 2.19 (4.01) | -45% [-2.05, -1.55]* | 11.25 (13.93) | -19% [-6.10, -0.04]* | 5.16 (8.11) | -36% [-3.40, -2.22]* | 5.32 (7.58) | -30% [-2.97, -1.44]* |
| flip_i9_R3W1 | 2.40 (3.86) | -38% [-1.71, -1.27]* | 6.95 (13.05) | -47% [-6.47, -4.81]* | 4.69 (7.41) | -37% [-3.70, -2.08]* | 3.65 (6.41) | -43% [-3.23, -2.38]* |
| sleepy_t04A | 0.87 (1.55) | -44% [-0.72, -0.64]* | 2.24 (3.89) | -43% [-1.77, -1.51]* | 2.10 (3.38) | -38% [-1.40, -1.17]* | 1.61 (3.34) | -52% [-1.85, -1.63]* |
| sleepy_t04B | 1.36 (2.19) | -38% [-0.92, -0.74]* | 6.50 (10.33) | -37% [-5.22, -2.62]* | 5.72 (9.41) | -39% [-4.75, -3.28]* | 5.82 (8.40) | -31% [-2.91, -2.25]* |
| sleepy_t06C | 2.50 (4.04) | -38% [-1.71, -1.35]* | 6.28 (10.19) | -38% [-4.52, -3.32]* | 5.23 (8.03) | -35% [-3.03, -2.60]* | 4.44 (7.89) | -44% [-3.77, -3.12]* |

sleepy/flip ratio of relative tip-median reduction: -0.399 / -0.412 = 0.97

harness: `smooth_rts_specICP | pseudo F1@8 0.8208 F1@4 0.6348 (f0 0.8180) |dn| 0.530 ev/100 8.85 detflk 5.52 dupblk 0.94 tipjit 1.28 | clips flip_i2 |dn| 0.223 ev 14.65; sleepy_t04A |dn| 0.553 ev 6.47; flip_i3_R1W1 |dn| 0.270 ev 17.51; flip_i9_R3W1 |dn| 0.327 ev 12.25; sleepy_t04B |dn| 0.720 ev 13.91; sleepy_t06C |dn| 0.653 ev 12.92 | ACCURACY ok STABILITY better (5 sig better / 0 sig worse of 14 vs h9)`


## Cost

- **Hardware.** CPU only, single core, no GPU. Memory is under 1 GB per process.
- **Per-frame CPU time** (`logs/timing.json`, process time):

  | clip | arms per frame | total | link prep | RTS smoothing | One Euro |
  |---|---|---|---|---|---|
  | sleepy_t04A | ~10.5 | 128 ms | 118 ms | 8 ms | 3 ms |
  | flip_i2 | ~6.7 | 47 ms | 41 ms | 4.5 ms | 1.9 ms |

  Link prep covers ICP, Hungarian matching, bridges and encoding. It is plain numpy and was not optimised. The machine was heavily shared during the timing run (load average 371), so treat these as upper bounds.
- **Latency.** Offline RTS needs W = 3 future frames, and the bridge needs up to G + 1 = 3. As a fixed-lag smoother that is about 3 frames: 1.5 s on flip, 3 s on sleepy. The One Euro variant has no latency.
- **Evaluation.** One full sweep configuration took about 1-2 minutes of wall time with 32 processes on a shared machine. 73 valid configurations were run.

## Commands

    PY=$PY
    cd $CAMPAIGN/ours_hc/temporal/cand_smooth_gap
    $PY build.py 1                                   # cached prep (links, transforms, bridges) for all 166 units
    $PY sweep.py rts1                                # etc.; every stage appends to logs/sweep.jsonl
    $PY final.py smooth_gap_rts_W3_G2 '{"mode":"rts","xform":"smooth_inc","lq_inc":0,"lq_base":0,"lq_L":0,"lq_theta":0,"gamma":1,"W":3,"G":2}'
    #   -> results/<name>/{preds_pseudo.json, preds_clips/, preds_full.json, metrics.json, final_report.json}; it calls
    $PY ../harness/evaluate.py --method smooth_gap_rts_W3_G2 --preds_pseudo results/smooth_gap_rts_W3_G2/preds_pseudo.json \
        --preds_clips results/smooth_gap_rts_W3_G2/preds_clips --ref h9 --out results/smooth_gap_rts_W3_G2/metrics.json
    $PY render.py smooth_gap_rts_W3_G2               # viz/ (approved clips only)
    $PY summarize.py                                 # results/summary_tables.md

The module also works through the harness: `run_postproc.py --module .../cand_smooth_gap/cand.py --base h9 --internals --kwargs '<cfg json>'`. I did not run it that way, because it writes into `harness/results/`. My driver calls the same API and the same `evaluate.py`.

## Visuals (internal use)

These are side by side, raw H9 on the left and smooth_gap on the right. Arms are coloured by track id, so colour changes on the left show H9's track breaks. Gap-filled arms are drawn thin.

| file | clip | window | H9 link events in window | playback |
|---|---|---|---|---|
| `viz/sleepy_t04A_worst30s.mp4` + `viz/sleepy_t04A_worst30s_contact.jpg` | sleepy_t04A | frames 109-139, t = 109-139 s | 38 | 4 fps |
| `viz/flip_i2_worst30s.mp4` + `viz/flip_i2_worst30s_contact.jpg` | flip_i2 | frames 7-67, t = 343.5-374 s | 80 | 6 fps |

Each window is the contiguous 30-s stretch with the most H9 events. Only the two approved clips are rendered.

## Deviations from the spec, and things to know

1. **Location.** The module is `cand_smooth_gap/cand.py`, as instructed, not `temporal/cand_smooth/`.
2. **Input.** byte_hyst and tube_hmm did not exist yet, so the input is raw H9 linked by the same ICP linker.
   - Gap filling therefore uses its own existence rule: an offline bridge between a track end and a track start up to 2 missing frames later.
   - Stacking with byte_hyst or tube_hmm is untested.
3. **Reconstruction.** `delta` replaces `direct`. Direct fails the guardrail even with no smoothing, as shown in sweep #2, #4 and #5.
4. **Smoothed ICP increments.** The body-frame transforms compose smoothed ICP increments rather than raw ones.
   - This was the largest single gain: tip jitter 1.342 (#28) to 0.920 (#42).
   - The spec-faithful raw-ICP version is still the best configuration of its own family and is reported in full (`smooth_rts_specICP`).
   - `xform=identity` (#39, tip jitter 0.953) was a diagnostic only. It does no motion compensation and would be wrong under real motion. It is not a candidate.
5. **Wider grid.** The RTS grid was extended beyond the spec: lq_base 1 and 3, half-steps, lq_inc, W = 3, and gamma = 1 on the top 3.
   - The selected W = 3 is smaller than the spec's W = 6, which agrees with the spec's "prefer small W".
   - The One Euro grid is the spec's 9 configurations plus 1 run with raw ICP. SG ran 2 configurations.
6. **Guardrail.** The selection guardrail adds ΔF1@8 ≥ -0.002 to the spec's ΔF1@4 ≥ -0.002.
7. **Logged bug, mine.** Sweep #3 (K = 16) ran with the cached K = 8 encodings because of a prep-cache bug. It is flagged INVALID in `logs/sweep.jsonl`, and #4 is the corrected rerun. The K = 16 and K = 32 results are only reconstruction checks.
8. **Uneven tuning landscape.** Tip jitter is non-monotone in lq_L and lq_base: for lq_L -1, -0.5, 0, 0.5, 1 it was 1.453, 1.404, 1.342, 1.341 and 1.466. The mean of the error-vector change is heavy-tailed, so neighbouring configurations within about 0.02 px are ties.
9. **Harness.** I found no harness bugs. One observation affects every method: the clip residual tip and base jitter metrics are measured after an ICP alignment that is itself noisy. On the pseudo-video, at rest, the median ICP error is 0.9 crop px at 150 px radius, so those clip metrics have an ICP-noise floor.
10. **Pseudo accuracy cannot improve through averaging.** Per-arm Chamfer to GT is unchanged by smoothing (mean change +0.002 px at rest, `diag_err.py`). The pseudo frames are the same photo every frame, so H9's errors are mostly constant within a sequence. Smoothing can only remove the frame-to-frame part.
11. **Pseudo frame 0** is slightly lower for all offline variants: F1@8 0.8180 vs 0.8193. Frame 0 has no past.

## Files

- **Code:** `cand.py`, `runlib.py`, `build.py`, `sweep.py`, `final.py`, `render.py`, `summarize.py`, `table.py`, `timing.py`, and the diagnostics `diag_err.py` and `diag_icp.py`.
- **Logs:**
  - `logs/sweep.jsonl`: every configuration, with full metrics.
  - `logs/sweep_table.md` and `logs/sweep_table.txt`.
  - `logs/prep_log_bj1.json`, `logs/final_*.log` and `logs/timing.json`.
- **Results:** `results/{smooth_gap_rts_W3_G2, smooth_rts_W3, smooth_oneeuro_causal, smooth_rts_specICP}/` and `results/summary_tables.md`.
- **Cache:** `cache/prep/*.pkl` holds the linking and transforms for each unit, including the time-reversed units. `cache/ref_h9.pkl` holds the H9 reference units.

## Full tuning log (all 74 runs; fold A = selection fold)

Keys not listed take the defaults: W = 6, gamma = 0, recon = delta, G = 0, xform = icp.

| # | stage | config | A dF1@8 | A dF1@4 | A R@8 | A tip-err jitter | B dF1@4 | B tip jitter | all \|dn\| | all ev/100 | clip res tip flip_i2 / sleepy_t04A | clip \|dn\| flip_i2 / sleepy_t04A | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | repr | mode=none recon=delta | -0.0001 | -0.0001 | 0.7549 | 1.724 | +0.0000 | 1.624 | 0.530 | 9.02 | 5.83 / 2.12 | 0.223 / 0.553 |
| 2 | repr | mode=none recon=direct | -0.0063 | -0.0105 | 0.7492 | 1.866 | -0.0078 | 1.741 | 0.530 | 9.25 | 5.95 / 2.24 | 0.223 / 0.553 |
| 3 | repr | mode=none recon=direct K=16 | -0.0063 | -0.0105 | 0.7492 | 1.866 | -0.0078 | 1.741 | 0.530 | 9.25 | 5.95 / 2.24 | 0.223 / 0.553 | INVALID (K ignored, rerun as #next)
| 4 | repr | mode=none recon=direct K=16 | -0.0019 | -0.0029 | 0.7532 | 1.807 | -0.0003 | 1.677 | 0.530 | 9.09 | 5.88 / 2.24 | 0.223 / 0.553 |
| 5 | repr | mode=none recon=direct K=32 | -0.0003 | -0.0011 | 0.7547 | 1.756 | -0.0000 | 1.649 | 0.530 | 9.04 | 5.87 / 2.19 | 0.223 / 0.553 |
| 6 | rts1 | mode=rts W=6 lq_base=-2 lq_L=-1 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0017 | -0.0034 | 0.7534 | 1.462 | -0.0052 | 1.388 | 0.530 | 8.83 | 3.48 / 0.77 | 0.223 / 0.553 |
| 7 | rts1 | mode=rts W=6 lq_base=-2 lq_L=-1 lq_theta=0 gamma=0 recon=delta G=0 | -0.0014 | -0.0016 | 0.7537 | 1.425 | -0.0028 | 1.337 | 0.530 | 8.84 | 3.97 / 0.99 | 0.223 / 0.553 |
| 8 | rts1 | mode=rts W=6 lq_base=-2 lq_L=-1 lq_theta=1 gamma=0 recon=delta G=0 | -0.0014 | -0.0033 | 0.7537 | 1.652 | -0.0052 | 1.602 | 0.530 | 8.94 | 4.98 / 1.51 | 0.223 / 0.553 |
| 9 | rts1 | mode=rts W=6 lq_base=-2 lq_L=0 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0020 | -0.0039 | 0.7532 | 1.436 | -0.0050 | 1.362 | 0.530 | 8.84 | 3.70 / 0.94 | 0.223 / 0.553 |
| 10 | rts1 | mode=rts W=6 lq_base=-2 lq_L=0 lq_theta=0 gamma=0 recon=delta G=0 | -0.0015 | -0.0015 | 0.7536 | 1.358 | -0.0027 | 1.272 | 0.530 | 8.83 | 4.07 / 1.10 | 0.223 / 0.553 |
| 11 | rts1 | mode=rts W=6 lq_base=-2 lq_L=0 lq_theta=1 gamma=0 recon=delta G=0 | -0.0011 | -0.0015 | 0.7539 | 1.560 | -0.0046 | 1.510 | 0.530 | 8.94 | 5.03 / 1.56 | 0.223 / 0.553 |
| 12 | rts1 | mode=rts W=6 lq_base=-2 lq_L=1 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0022 | -0.0038 | 0.7530 | 1.645 | -0.0059 | 1.581 | 0.530 | 8.93 | 4.23 / 1.44 | 0.223 / 0.553 |
| 13 | rts1 | mode=rts W=6 lq_base=-2 lq_L=1 lq_theta=0 gamma=0 recon=delta G=0 | -0.0013 | -0.0013 | 0.7538 | 1.527 | -0.0032 | 1.460 | 0.530 | 8.92 | 4.51 / 1.53 | 0.223 / 0.553 |
| 14 | rts1 | mode=rts W=6 lq_base=-2 lq_L=1 lq_theta=1 gamma=0 recon=delta G=0 | -0.0015 | -0.0011 | 0.7536 | 1.634 | -0.0046 | 1.589 | 0.530 | 8.99 | 5.31 / 1.86 | 0.223 / 0.553 |
| 15 | rts1 | mode=rts W=6 lq_base=-1 lq_L=-1 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0017 | -0.0038 | 0.7534 | 1.474 | -0.0053 | 1.389 | 0.530 | 8.83 | 3.49 / 0.77 | 0.223 / 0.553 |
| 16 | rts1 | mode=rts W=6 lq_base=-1 lq_L=-1 lq_theta=0 gamma=0 recon=delta G=0 | -0.0009 | -0.0018 | 0.7542 | 1.427 | -0.0024 | 1.335 | 0.530 | 8.83 | 3.97 / 0.98 | 0.223 / 0.553 |
| 17 | rts1 | mode=rts W=6 lq_base=-1 lq_L=-1 lq_theta=1 gamma=0 recon=delta G=0 | -0.0011 | -0.0023 | 0.7539 | 1.648 | -0.0040 | 1.596 | 0.530 | 8.92 | 4.98 / 1.51 | 0.223 / 0.553 |
| 18 | rts1 | mode=rts W=6 lq_base=-1 lq_L=0 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0019 | -0.0041 | 0.7532 | 1.434 | -0.0045 | 1.346 | 0.530 | 8.84 | 3.69 / 0.93 | 0.223 / 0.553 |
| 19 | rts1 | mode=rts W=6 lq_base=-1 lq_L=0 lq_theta=0 gamma=0 recon=delta G=0 | -0.0012 | -0.0010 | 0.7539 | 1.348 | -0.0021 | 1.257 | 0.530 | 8.83 | 4.06 / 1.08 | 0.223 / 0.553 |
| 20 | rts1 | mode=rts W=6 lq_base=-1 lq_L=0 lq_theta=1 gamma=0 recon=delta G=0 | -0.0008 | -0.0008 | 0.7542 | 1.551 | -0.0036 | 1.498 | 0.530 | 8.93 | 5.03 / 1.55 | 0.223 / 0.553 |
| 21 | rts1 | mode=rts W=6 lq_base=-1 lq_L=1 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0022 | -0.0037 | 0.7530 | 1.631 | -0.0052 | 1.567 | 0.530 | 8.93 | 4.22 / 1.43 | 0.223 / 0.553 |
| 22 | rts1 | mode=rts W=6 lq_base=-1 lq_L=1 lq_theta=0 gamma=0 recon=delta G=0 | -0.0010 | -0.0005 | 0.7541 | 1.520 | -0.0025 | 1.446 | 0.530 | 8.91 | 4.50 / 1.51 | 0.223 / 0.553 |
| 23 | rts1 | mode=rts W=6 lq_base=-1 lq_L=1 lq_theta=1 gamma=0 recon=delta G=0 | -0.0010 | -0.0005 | 0.7541 | 1.614 | -0.0028 | 1.574 | 0.530 | 8.96 | 5.30 / 1.85 | 0.223 / 0.553 |
| 24 | rts1 | mode=rts W=6 lq_base=0 lq_L=-1 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0020 | -0.0041 | 0.7532 | 1.525 | -0.0060 | 1.440 | 0.530 | 8.84 | 3.52 / 0.84 | 0.223 / 0.553 |
| 25 | rts1 | mode=rts W=6 lq_base=0 lq_L=-1 lq_theta=0 gamma=0 recon=delta G=0 | -0.0004 | -0.0017 | 0.7546 | 1.453 | -0.0011 | 1.341 | 0.530 | 8.82 | 3.96 / 1.01 | 0.223 / 0.553 |
| 26 | rts1 | mode=rts W=6 lq_base=0 lq_L=-1 lq_theta=1 gamma=0 recon=delta G=0 | -0.0006 | -0.0013 | 0.7544 | 1.653 | -0.0027 | 1.577 | 0.530 | 8.89 | 4.99 / 1.50 | 0.223 / 0.553 |
| 27 | rts1 | mode=rts W=6 lq_base=0 lq_L=0 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0016 | -0.0039 | 0.7535 | 1.454 | -0.0057 | 1.363 | 0.530 | 8.83 | 3.73 / 0.96 | 0.223 / 0.553 |
| 28 | rts1 | mode=rts W=6 lq_base=0 lq_L=0 lq_theta=0 gamma=0 recon=delta G=0 | -0.0003 | -0.0006 | 0.7547 | 1.342 | -0.0009 | 1.228 | 0.530 | 8.83 | 4.06 / 1.07 | 0.223 / 0.553 |
| 29 | rts1 | mode=rts W=6 lq_base=0 lq_L=0 lq_theta=1 gamma=0 recon=delta G=0 | +0.0000 | -0.0004 | 0.7550 | 1.520 | -0.0013 | 1.442 | 0.530 | 8.88 | 4.95 / 1.52 | 0.223 / 0.553 |
| 30 | rts1 | mode=rts W=6 lq_base=0 lq_L=1 lq_theta=-1 gamma=0 recon=delta G=0 | -0.0018 | -0.0041 | 0.7534 | 1.606 | -0.0062 | 1.528 | 0.530 | 8.92 | 4.21 / 1.42 | 0.223 / 0.553 |
| 31 | rts1 | mode=rts W=6 lq_base=0 lq_L=1 lq_theta=0 gamma=0 recon=delta G=0 | -0.0004 | -0.0009 | 0.7546 | 1.466 | -0.0010 | 1.359 | 0.530 | 8.89 | 4.45 / 1.47 | 0.223 / 0.553 |
| 32 | rts1 | mode=rts W=6 lq_base=0 lq_L=1 lq_theta=1 gamma=0 recon=delta G=0 | +0.0001 | +0.0003 | 0.7551 | 1.523 | -0.0014 | 1.461 | 0.530 | 8.91 | 5.22 / 1.79 | 0.223 / 0.553 |
| 33 | rts2 | mode=rts lq_base=1 lq_L=0 lq_theta=0 | -0.0008 | -0.0023 | 0.7542 | 1.504 | -0.0024 | 1.425 | 0.530 | 8.86 | 4.14 / 1.22 | 0.223 / 0.553 |
| 34 | rts2 | mode=rts lq_base=3 lq_L=0 lq_theta=0 | -0.0016 | -0.0041 | 0.7535 | 1.657 | -0.0042 | 1.617 | 0.530 | 8.90 | 4.24 / 1.34 | 0.223 / 0.553 |
| 35 | rts2 | mode=rts lq_base=0 lq_L=0 lq_theta=-0.5 | -0.0014 | -0.0021 | 0.7537 | 1.397 | -0.0034 | 1.295 | 0.530 | 8.84 | 3.77 / 0.97 | 0.223 / 0.553 |
| 36 | rts2 | mode=rts lq_base=0 lq_L=0 lq_theta=0.5 | +0.0002 | +0.0001 | 0.7551 | 1.369 | -0.0005 | 1.268 | 0.530 | 8.86 | 4.48 / 1.27 | 0.223 / 0.553 |
| 37 | rts2 | mode=rts lq_base=0 lq_L=-0.5 lq_theta=0 | -0.0001 | -0.0010 | 0.7549 | 1.404 | -0.0007 | 1.293 | 0.530 | 8.82 | 3.97 / 1.01 | 0.223 / 0.553 |
| 38 | rts2 | mode=rts lq_base=0 lq_L=0.5 lq_theta=0 | -0.0004 | -0.0007 | 0.7546 | 1.341 | -0.0013 | 1.224 | 0.530 | 8.85 | 4.23 / 1.25 | 0.223 / 0.553 |
| 39 | xf | mode=rts xform=identity lq_base=0 lq_L=0 lq_theta=0 | -0.0004 | -0.0007 | 0.7546 | 0.953 | -0.0080 | 0.918 | 0.530 | 8.80 | 3.81 / 1.07 | 0.223 / 0.553 |
| 40 | xf | mode=rts xform=smooth_inc lq_inc=-2 lq_base=0 lq_L=0 lq_theta=0 | -0.0006 | -0.0010 | 0.7544 | 0.955 | -0.0063 | 0.909 | 0.530 | 8.80 | 3.95 / 1.07 | 0.223 / 0.553 |
| 41 | xf | mode=rts xform=smooth_inc lq_inc=-1 lq_base=0 lq_L=0 lq_theta=0 | -0.0002 | +0.0003 | 0.7548 | 0.922 | -0.0023 | 0.875 | 0.530 | 8.85 | 3.96 / 1.07 | 0.223 / 0.553 |
| 42 | xf | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=0 | -0.0002 | +0.0014 | 0.7548 | 0.920 | -0.0003 | 0.853 | 0.530 | 8.87 | 3.92 / 1.07 | 0.223 / 0.553 |
| 43 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=-1 lq_L=0 lq_theta=0 | -0.0004 | +0.0031 | 0.7546 | 0.945 | -0.0031 | 0.916 | 0.530 | 8.90 | 3.75 / 1.08 | 0.223 / 0.553 |
| 44 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=1 lq_L=0 lq_theta=0 | -0.0013 | -0.0023 | 0.7538 | 1.310 | -0.0016 | 1.249 | 0.530 | 8.85 | 4.02 / 1.22 | 0.223 / 0.553 |
| 45 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=-1 lq_theta=0 | -0.0002 | +0.0006 | 0.7548 | 1.014 | -0.0009 | 0.958 | 0.530 | 8.85 | 3.82 / 1.01 | 0.223 / 0.553 |
| 46 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=1 lq_theta=0 | -0.0004 | +0.0018 | 0.7546 | 1.318 | -0.0011 | 1.250 | 0.530 | 8.93 | 4.30 / 1.47 | 0.223 / 0.553 |
| 47 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=-1 | -0.0023 | -0.0021 | 0.7528 | 1.039 | -0.0054 | 1.016 | 0.530 | 8.87 | 3.54 / 0.96 | 0.223 / 0.553 |
| 48 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=1 | +0.0000 | +0.0008 | 0.7550 | 1.313 | +0.0001 | 1.267 | 0.530 | 8.92 | 4.97 / 1.51 | 0.223 / 0.553 |
| 49 | rts3 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=-0.5 | -0.0010 | -0.0011 | 0.7540 | 0.969 | -0.0026 | 0.919 | 0.530 | 8.86 | 3.68 / 0.97 | 0.223 / 0.553 |
| 50 | rts3 | mode=rts xform=smooth_inc lq_inc=1 lq_base=0 lq_L=0 lq_theta=0 | -0.0004 | -0.0004 | 0.7546 | 1.146 | +0.0004 | 1.057 | 0.530 | 8.84 | 4.09 / 1.07 | 0.223 / 0.553 |
| 51 | rts4 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=0 gamma=1 | -0.0006 | +0.0015 | 0.7544 | 0.909 | -0.0010 | 0.848 | 0.530 | 8.88 | 3.63 / 0.92 | 0.223 / 0.553 |
| 52 | rts4 | mode=rts xform=smooth_inc lq_inc=0 lq_base=-1 lq_L=0 lq_theta=0 gamma=1 | -0.0009 | +0.0015 | 0.7542 | 0.909 | -0.0034 | 0.874 | 0.530 | 8.90 | 3.50 / 0.93 | 0.223 / 0.553 |
| 53 | rts4 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=-0.5 gamma=1 | -0.0017 | -0.0011 | 0.7534 | 0.966 | -0.0039 | 0.932 | 0.530 | 8.87 | 3.41 / 0.86 | 0.223 / 0.553 |
| 54 | rts4 | mode=rts xform=smooth_inc lq_inc=0 W=3 lq_base=0 lq_L=0 lq_theta=0 | -0.0001 | +0.0014 | 0.7549 | 0.916 | +0.0004 | 0.852 | 0.530 | 8.87 | 4.01 / 1.07 | 0.223 / 0.553 |
| 55 | rts4 | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=0 tiphalf=True | -0.0002 | -0.0021 | 0.7548 | 1.455 | +0.0001 | 1.364 | 0.530 | 8.90 | 4.82 / 1.64 | 0.223 / 0.553 |
| 56 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=0.3 beta=0.0 | -0.0023 | -0.0025 | 0.7529 | 1.215 | -0.0030 | 1.133 | 0.530 | 8.96 | 4.59 / 1.45 | 0.223 / 0.553 |
| 57 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=0.3 beta=0.05 | -0.0006 | -0.0000 | 0.7544 | 1.350 | -0.0013 | 1.260 | 0.530 | 8.98 | 5.17 / 1.60 | 0.223 / 0.553 |
| 58 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=0.3 beta=0.2 | +0.0000 | +0.0001 | 0.7550 | 1.505 | +0.0000 | 1.411 | 0.530 | 9.03 | 5.46 / 1.78 | 0.223 / 0.553 |
| 59 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=0.6 beta=0.0 | -0.0010 | -0.0006 | 0.7540 | 1.331 | -0.0009 | 1.236 | 0.530 | 8.98 | 5.01 / 1.68 | 0.223 / 0.553 |
| 60 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=0.6 beta=0.05 | +0.0003 | -0.0001 | 0.7552 | 1.435 | -0.0001 | 1.329 | 0.530 | 9.00 | 5.32 / 1.76 | 0.223 / 0.553 |
| 61 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=0.6 beta=0.2 | +0.0003 | -0.0006 | 0.7552 | 1.541 | -0.0002 | 1.445 | 0.530 | 9.04 | 5.55 / 1.86 | 0.223 / 0.553 |
| 62 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=1.0 beta=0.0 | -0.0001 | -0.0005 | 0.7549 | 1.438 | -0.0003 | 1.334 | 0.530 | 8.98 | 5.30 / 1.82 | 0.223 / 0.553 |
| 63 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=1.0 beta=0.05 | +0.0000 | +0.0000 | 0.7550 | 1.502 | +0.0004 | 1.395 | 0.530 | 9.01 | 5.48 / 1.86 | 0.223 / 0.553 |
| 64 | oneeuro | mode=oneeuro xform=filter_inc lq_inc=0 mincutoff=1.0 beta=0.2 | +0.0000 | -0.0007 | 0.7550 | 1.582 | -0.0003 | 1.483 | 0.530 | 9.04 | 5.59 / 1.92 | 0.223 / 0.553 |
| 65 | oneeuro | mode=oneeuro xform=icp mincutoff=0.6 beta=0.05 | +0.0000 | -0.0006 | 0.7550 | 1.506 | -0.0003 | 1.398 | 0.530 | 9.00 | 5.31 / 1.76 | 0.223 / 0.553 |
| 66 | sg | mode=sg xform=smooth_inc lq_inc=0 sg_win=5 | +0.0012 | +0.0007 | 0.7561 | 1.208 | +0.0026 | 1.104 | 0.530 | 8.92 | 5.14 / 1.50 | 0.223 / 0.553 |
| 67 | sg | mode=sg xform=smooth_inc lq_inc=0 sg_win=7 | +0.0009 | +0.0011 | 0.7558 | 1.073 | +0.0024 | 0.963 | 0.530 | 8.96 | 5.03 / 1.25 | 0.223 / 0.553 |
| 68 | gap | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=0 gamma=1 G=1 | +0.0028 | +0.0013 | 0.7643 | 0.954 | -0.0016 | 0.897 | 0.331 | 5.28 | 3.44 / 1.00 | 0.248 / 0.339 |
| 69 | gap | mode=rts xform=smooth_inc lq_inc=0 lq_base=0 lq_L=0 lq_theta=0 gamma=1 G=2 | +0.0036 | +0.0006 | 0.7691 | 0.971 | -0.0018 | 0.914 | 0.266 | 4.21 | 3.37 / 1.02 | 0.261 / 0.275 |
| 70 | gap | mode=rts xform=smooth_inc lq_inc=0 W=3 lq_base=0 lq_L=0 lq_theta=0 gamma=1 | -0.0005 | +0.0011 | 0.7545 | 0.891 | -0.0006 | 0.843 | 0.530 | 8.87 | 3.80 / 0.94 | 0.223 / 0.553 |
| 71 | gap | mode=oneeuro xform=filter_inc lq_inc=0 G=1 mincutoff=0.6 beta=0.0 | +0.0028 | -0.0023 | 0.7720 | 1.411 | -0.0038 | 1.341 | 0.344 | 5.56 | 4.27 / 1.76 | 0.401 / 0.326 |
| 72 | gap | mode=oneeuro xform=filter_inc lq_inc=0 G=2 mincutoff=0.6 beta=0.0 | +0.0024 | -0.0048 | 0.7787 | 1.432 | -0.0069 | 1.359 | 0.282 | 4.77 | 4.10 / 1.75 | 0.548 / 0.259 |
| 73 | gap2 | mode=rts xform=smooth_inc lq_inc=0 W=3 lq_base=0 lq_L=0 lq_theta=0 gamma=1 G=1 | +0.0027 | +0.0017 | 0.7643 | 0.942 | -0.0009 | 0.897 | 0.328 | 5.26 | 3.59 / 1.03 | 0.261 / 0.336 |
| 74 | gap2 | mode=rts xform=smooth_inc lq_inc=0 W=3 lq_base=0 lq_L=0 lq_theta=0 gamma=1 G=2 | +0.0035 | +0.0014 | 0.7691 | 0.958 | -0.0009 | 0.916 | 0.265 | 4.20 | 3.50 / 1.05 | 0.261 / 0.272 |
