# VERIFY: ens_vote (adversarial check, 2026-11-26)

The verifier's scripts and outputs are in `../verify_ens_vote/`, which is outside this folder. The only file written here is this one.

## 1. Re-run: reproduced exactly

| run | what I did | result |
|---|---|---|
| `ens_vote` (chosen config) | Re-ran the eval command through a copy of `run_local.py` writing to `verify_ens_vote/results/` | `preds_pseudo.json` and both approved-clip prediction files are byte-identical to the candidate's. Summary line identical: pseudo F1@8 0.8302, F1@4 0.6416, \|dn\| 0.505, ev/100 8.79; sleepy_t04A 0.501/5.74; flip_i2 0.210/15.73; harness verdict 2 sig better / 0 worse |
| `ens_vote_byte_hyst_lo01` (stack) | Same | Byte-identical. F1@8 0.8323, F1@4 0.6419, \|dn\| 0.260; sleepy_t04A 0.240/3.04; flip_i2 0.108/15.94; 10 better / 0 worse |
| `byte_hyst_ref_lo01` (reference) | Compared with `cand_byte_hyst/runs/test_s1_lo0.1_r5_a0.3` | 0 of 5120 pseudo frames differ in arm count |
| byte_hyst code | sha256 of `byte_hyst_snapshot.py` | Equals `../cand_byte_hyst/cand.py` |

**Val, single frame (`val_check.py`).** I regenerated the predictions from the cached internals and scored them with paper `match_arms`, with a group bootstrap over `split_group_id`.
- Identity path (w = 1, theta = 0): 0 of 478 count mismatches against `cache/h9/val_preds.json`.
- Chosen config: F1@8 **0.8288** vs H9 0.8217, a difference of +0.0071 [+0.0022, +0.0123].
- F1@4: 0.6433 vs 0.6373, +0.0060 [−0.0003, +0.0124].
- Both match the claim.

**Held-out fold B (`foldb_boot.py`, 50 groups, 2560 frames).**

| comparison | F1@8 | F1@4 |
|---|---|---|
| ens_vote − H9 | +0.010 [+0.004, +0.019] | +0.011 [+0.003, +0.022] |
| stack − byte_hyst | +0.011 [+0.005, +0.019] | +0.010 [+0.001, +0.020] |

The chosen config also ranks first on fold B among the 60 eligible configs. The selection was not lucky.

## 2. Leakage, cheating and degenerate stability

**Test data and ground truth.**
- No test file is referenced anywhere in the code.
- Ground truth is read only in the scoring scripts (`sweep.py`, `val_eval.py`, `val_boot.py`, `compare.py`), never inside `process`.

**Selection.**
- The rule (best fold-A F1@8 subject to F1@4 >= 0.6459) does pick the chosen row out of all 95 logged configs.
- `val_grid.jsonl` was written at 18:11, after the extension grid (17:17–17:58), and it does not contain the chosen config. Val was not used to tune.
- The extension grid was added after looking at the fold-A spec-grid results. This is disclosed. Only fold A was used for it, and the 3 avg-geometry rows were part of it.

**Shared caveat.** The pseudo-video and the val crops are the images that H9's and D4's checkpoints were selected on (per the D4 LEDGER: "train on train, select on val"). This is a mild optimism that applies to every candidate, not something ens_vote introduced.

**No arm dropping.**
- Mean arm count error vs ground truth on the pseudo-video is closer to zero than H9's:

  | method | rest | move |
  |---|---|---|
  | H9 | −1.40 | −1.87 |
  | ens_vote | −1.27 | −1.69 |
  | stack | −1.21 | −1.60 |

- On val: 8.55 arms per crop vs 8.43 for H9.
- On sleepy_t04A: 10.9 vs 10.5. ens_vote adds 255 arms and drops 28 over 600 frames.
- On flip_i2: 6.73 vs 6.70 (5 added, 1 dropped).

**No freezing or lag** (`lag_check.py`, pseudo move regime, matched arms with true motion >= 2 px).

| method | distance to GT(t) | distance to GT(t−1) | fraction closer to the previous frame's GT |
|---|---|---|---|
| H9, fold B | 3.15 | 4.27 | 0.256 |
| ens_vote | 3.13 | 4.27 | 0.264 |
| stack | 3.14 | 4.28 | 0.266 |

The method is per-frame and byte_hyst emits only the current frame's proposal, so lag is structurally absent, and the measurement confirms it.

## 3. Visual check

Sheets are in `verify_ens_vote/viz/`. They cover only the approved clips (flip_i2 and sleepy_t04A) and show H9 | D4 | ens_vote | stack.

**sleepy_t04A, frames 339–346.**
- Most of the arms ens_vote adds are real arms that H9 drops for a frame: the long right-hand arm at t = 343–345.
- The stack also recovers the curled upper-right arm at t = 340 and t = 343.
- Some of the additions are short stubs on the lower-left near the disc. They may be small arms, but some could be spurs.
- At frames 498–505, many long arms that D4 sees are missed by H9, ens_vote and the stack alike, because `add_d4` never fires. The rest-regime recall gap is only partly closed.

**flip_i2.**
- An arm coming into view is gained earlier, not lost:
  - t = 358.5: ens_vote adds the real lower-left arm.
  - t = 360.0: it shows the upper-right arm one frame before H9.
- On the hardest edge-on frames, the stack emits garbage:
  - t = 359.0: a bundle of 4 near-parallel green duplicates along one arm (6 arms against H9's 2).
  - t = 404.5: a zig-zag short trace plus hooked fragments (6 arms against H9's 4). byte_hyst alone has a plausible 4 on that frame.
- Over the clip, near-duplicate pairs within 8 px are rare: 3 frames for the stack vs 1 frame for H9 or byte_hyst. On sleepy_t04A, ens_vote reduces near-duplicate pairs (1.16 vs 1.77 per 100 arms).

**Averaged geometry costs tip steadiness on real motion.** flip_i2 tip residual relative to H9:

| variant | tip residual |
|---|---|
| ens_vote, avg geometry | +0.54 src px* |
| ens_vote, H9 geometry (`ens_vote_w08_tm01`) | +0.075 |
| stack, avg geometry | +0.62* |
| stack, H9 geometry (my run `stack_h9geom_lo01`) | +0.27* |

The pseudo-video says the opposite: avg geometry lowers tip-error jitter (−0.10*). The pseudo frames are warps of a single still image, so they may not reproduce the per-frame H9/D4 disagreement seen on real video. This is unresolved.

The H9-geometry stack gives:
- pseudo F1@8 0.8298, F1@4 0.6373;
- sleepy_t04A \|dn\| 0.244 and events 2.77, which is fewer events than the avg version.

## 4. Other checks

- **Cost arithmetic checks out.** At batch 32, combined throughput is 1/(1/85 + 1/200) ≈ 60 crops/s. At batch 1, D4's 8.6 ms on top of H9's ~17 ms is ≈ +50% latency.
- **CPU post-processing is a real cost.** As written, NumPy post-processing takes 25–37 ms per frame, more than both networks together. The claim of under 1 ms on GPU has not been demonstrated.
- **The candidate's own negatives are confirmed:**
  - `add_d4` is inert in every row.
  - H9 and D4 scores are highly correlated.
  - The stability gain of ens_vote alone is narrow: 1 of 6 clips is significant on \|dn\|.
  - Pseudo dup-blink gets worse (+0.36*).

## Corrected verdict

The claims are **reproduced and honest**. I found no leakage, no test use, no undisclosed tuning, no arm dropping and no lag.

**ens_vote alone is a real single-frame accuracy gain, not a stability method.**
- F1@8 rises about +0.007 to +0.010 and F1@4 about +0.006 to +0.011.
- The gain holds on held-out fold B (CIs exclude 0 at both tolerances) and on val at 8 px.
- On the resting clip it brings a modest drop in appear/vanish events.
- Most of the 8-px val gain comes from the D4 vote rather than simply lowering the threshold:

  | variant | val F1@8 vs H9 | val F1@4 vs H9 |
  |---|---|---|
  | lowering H9's threshold alone (theta −0.1) | +0.003, n.s. | −0.004* |
  | the D4 vote with H9 geometry | +0.005* | |

**Stacked under byte_hyst, it is the most accurate stable combination tested.**
- About +0.01 F1@8 and F1@4 over byte_hyst alone on fold B.
- Better rest stability on sleepy_t04A.

**Two caveats the candidate under-weighted:**
1. Averaging geometry with D4 (`geom=avg`) makes tips less steady on the real moving clip: flip_i2 tip residual is +0.54 src px alone and +0.62 stacked, versus +0.08 and +0.27 with H9 geometry. Prefer `geom=h9` if tip steadiness matters. That gives up about 0.005 F1@4.
2. On edge-on frames the stack occasionally emits garbage or duplicate curves that byte_hyst alone does not.

**Worth it only where a second network plus optimised post-processing is affordable.**
