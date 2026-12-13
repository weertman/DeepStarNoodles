# byte_hyst: track-level two-threshold hysteresis with EMA scores, on H9 (2026-11-26)

**Verdict: it helps.** On the H9 proposals, the online version halves pseudo-video arm-count flicker. |dn| goes from 0.530 to 0.275 (−0.255, CI −0.288 to −0.222), and link events per 100 arm-frames go from 9.01 to 4.84. Accuracy holds: F1@8 rises 0.8210 → 0.8229 (+0.0019, CI +0.0004 to +0.0035), F1@4 is unchanged (+0.0008, CI −0.0004 to +0.0021), and recall at 8 px rises by 0.0042 (CI +0.0022 to +0.0063). So the gain does not come from dropping arms. |dn| is significantly lower on all 6 real clips. On sleepy_t04A it goes 0.553 → 0.304, with events 6.47 → 3.43. Harness verdict: `ACCURACY ok STABILITY better (12 sig better / 0 sig worse of 14 vs h9)`.

It does not fix the fast-motion failures. On flip_i2, events per 100 are unchanged (−0.22, CI −1.40 to +0.75) and jumps are not reduced. It also adds a small amount of localisation jitter: pseudo tip-error jitter +0.05 px (significant), and residual tip jitter +0.27 to +0.48 src px on sleepy_t04B and sleepy_t06C. That happens because arms carried on low scores are less precise: P@4 is only 0.32.

Everything in this report is internal. The clips are unlabelled. The two rendered clips are the approved ones (flip_i2, sleepy_t04A). The 4 extra clips appear only as numbers.

## What was implemented (cand.py)

The spec is implemented as written. Small deviations are marked **[dev]**.

- **Candidates per frame.** Proposals with score ≥ tau_lo survive symmetric NMS at radius r. This uses `nms_keep` from the harness snapshot on the cached `nms_m`. Polylines come from `api.curves(f, 100)`.
- **Motion.** Rigid motion t−1 → t comes from `common.icp` (trim 0.8). It is fitted on H9's kept (keep==True) curves in source px, resampled every 4 px. If either frame has fewer than 3 kept arms, the motion is identity. Each live track's last curve is stored in source px, warped by this motion and mapped into frame t crop px.
- **Matching.** Cost is symmetric Chamfer in crop px, matched with a gated Hungarian.
  - **[dev]** Pairs above the gate are set to 1e6 before `linear_sum_assignment`. `common.hung` would instead assign first and drop over-gate pairs afterwards, which can lose valid pairs.
  - **[dev]** For speed, a coarse Chamfer on every 3rd point pre-screens pairs. Pairs with coarse cost > gate + 12 px get the 1e6 cost and every other pair gets the exact 100-point value. It is verified bit-identical (same proposals, same ids on every frame) to the exact computation on flip_i2 and sleepy_t04A under two configs, and it is 2.5–3× faster.
- **Track lifecycle.** As specified: stage 1 matches tracks to candidates with score ≥ tau_hi. Stage 2 matches the remaining tracks to the remaining candidates with score ≥ tau_lo; that includes any high-score candidate left over from stage 1.
  - Score update: s~ ← (1−α)s~ + α·s_t.
  - A track is born from an unmatched candidate with score ≥ tau_birth, starting at hits = 1. It is confirmed when hits ≥ min_hits, or immediately if s_t ≥ tau_instant. It is deleted when misses > max_age.
- **Emission.** A track is emitted at t if it is confirmed, matched at t, and has s~ ≥ tau_keep. A final symmetric NMS at 5 px follows, ranked by s~ and using the same `nms_m`. There is no gap emission. The output is `{'arms', 'ids'}`, so `idsw_own` is scored.
- **Offline mode.** A forward pass and a time-reversed pass (using the inverse of each forward motion). A proposal is emitted if either pass emits it, followed by the final NMS. A backward-only track takes the forward id it shares the most detections with.
- **[dev] Clip detection gaps.** Where a clip skips frames (one 1-s gap in flip_i2), the skipped frames are added to every track's misses.
- **Self-test.** With tau_lo = 0.31, r = 5 and α = 1, the output is exactly raw H9: every diff is 0.0000 on fold A and on both clips (`logs/selftest.log`). Every α = 1 row in stage 1 is likewise identical to H9 at r = 5. That is expected: with α = 1 and tau_keep = 0.31, a low-score continuation can never be emitted.
- **[dev] Runner.** `harness/run_postproc.py` writes into `harness/results/`, but I was allowed to write only in this folder. So `sweep.py` and `final.py` reproduce its contract (the same `api.iter_units` input and `process()` signature). They score with the harness's own `evaluate.py` functions, imported unchanged. The final numbers come from running `harness/evaluate.py` itself, with `--out` inside this folder.

**Fold A**, fixed before the sweep: the pseudo sequences whose `split_group_id` g has `int(sha1('foldA'+g))` even. That gives 83 sequences (40 rest, 43 move). The other 77 form fold B, which was not used for selection. All tuning used fold A plus the two approved clips.

## Tuning log (every configuration; full table: logs/tables.md, logs/all_configs.tsv, raw: logs/stage*.jsonl)

**Selection rule, fixed before the sweep:** minimise fold-A pseudo |dn| plus sleepy_t04A |dn|, subject to ACCURACY ok on fold A and fold-A F1@4 ≥ H9 − 0.003.

**Added guard: fold-A R@8 not below H9 (point estimate ≥ 0).** This guard comes from the task rule "never pick a config that wins stability by dropping arms". I added it after seeing stage 1 (NMS radius 8 lowers recall) and partial stage-2 results (tau_birth ≥ 0.35 lowers recall), so it was not pre-registered with the rule. The pure-rule winner is reported and evaluated below.

**Load.** The machine was heavily shared, with load averages of 120–360 on 64 cores, so each config took about 2 minutes. That forced the stage-2 budget below.

In the tables, H9 on fold A is F1@8 0.8411, F1@4 0.6482, R@8 0.7815, |dn| 0.487, flip_i2 |dn| 0.223 and sleepy |dn| 0.553 (6.47 events per 100).
- `*` marks a clip difference whose block-bootstrap CI excludes 0.
- "low-score arms" are output arms whose own proposal scored below 0.31 in that frame. P@8 and P@4 are their fold-A precision.
- 94 configs were run in total, plus the identity self-test and one pipeline test (`runs/test_s1_lo0.1_r5_a0.3`, the same as `s1_lo0.1_r5.0_a0.3`).

### Stage 1 (24 configs: tau_lo × r × α; tau_hi = tau_birth = tau_keep = 0.31, min_hits 1, max_age 1, gate 16)

| config | rule | R@8 >= H9 | objective | dF1@8 | dF1@4 | dR@8 | A \|dn\| | A rest \|dn\| | flip_i2 \|dn\| | sleepy \|dn\| | sleepy ev/100 | low-score arms n / P@8 / P@4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1_lo0.1_r5.0_a1.0 | ok | yes | 1.039 | +0.0000 | +0.0000 | +0.0000 | 0.487 | 0.445 | 0.223 | 0.553 | 6.47 | 0 / 0.00 / 0.00 |
| s1_lo0.1_r5.0_a0.5 | ok | yes | 0.671 | +0.0013 | +0.0005 | +0.0024 | 0.312 | 0.290 | 0.159* | 0.359* | 3.94 | 348 / 0.64 / 0.33 |
| s1_lo0.1_r5.0_a0.3 | ok | yes | 0.566 | +0.0017 | +0.0004 | +0.0039 | 0.249 | 0.231 | 0.134* | 0.317* | 3.55 | 499 / 0.63 / 0.30 |
| s1_lo0.1_r8.0_a1.0 | ok | no | 1.014 | -0.0024 | -0.0021 | -0.0072 | 0.465 | 0.418 | 0.217 | 0.549 | 6.40 | 0 / 0.00 / 0.00 |
| s1_lo0.1_r8.0_a0.5 | ok | no | 0.649 | -0.0014 | -0.0015 | -0.0051 | 0.297 | 0.256 | 0.153* | 0.352* | 4.03 | 324 / 0.62 / 0.32 |
| s1_lo0.1_r8.0_a0.3 | ok | no | 0.543 | -0.0011 | -0.0020 | -0.0036 | 0.229 | 0.201 | 0.127* | 0.314* | 3.64 | 474 / 0.60 / 0.28 |
| s1_lo0.15_r5.0_a1.0 | ok | yes | 1.039 | +0.0000 | +0.0000 | +0.0000 | 0.487 | 0.445 | 0.223 | 0.553 | 6.47 | 0 / 0.00 / 0.00 |
| s1_lo0.15_r5.0_a0.5 | ok | yes | 0.692 | +0.0016 | +0.0005 | +0.0034 | 0.320 | 0.301 | 0.159* | 0.372* | 4.08 | 353 / 0.63 / 0.32 |
| s1_lo0.15_r5.0_a0.3 | ok | yes | 0.589 | +0.0021 | +0.0003 | +0.0054 | 0.255 | 0.231 | 0.134* | 0.334* | 3.71 | 517 / 0.62 / 0.29 |
| s1_lo0.15_r8.0_a1.0 | ok | no | 1.014 | -0.0024 | -0.0021 | -0.0072 | 0.465 | 0.418 | 0.217 | 0.549 | 6.40 | 0 / 0.00 / 0.00 |
| s1_lo0.15_r8.0_a0.5 | ok | no | 0.672 | -0.0015 | -0.0017 | -0.0046 | 0.300 | 0.271 | 0.153* | 0.372* | 4.20 | 329 / 0.61 / 0.32 |
| s1_lo0.15_r8.0_a0.3 | ok | no | 0.556 | -0.0012 | -0.0022 | -0.0029 | 0.229 | 0.206 | 0.127* | 0.327* | 3.78 | 484 / 0.59 / 0.27 |
| s1_lo0.2_r5.0_a1.0 | ok | yes | 1.039 | +0.0000 | +0.0000 | +0.0000 | 0.487 | 0.445 | 0.223 | 0.553 | 6.47 | 0 / 0.00 / 0.00 |
| s1_lo0.2_r5.0_a0.5 | ok | yes | 0.712 | +0.0017 | +0.0004 | +0.0043 | 0.327 | 0.310 | 0.172 | 0.386* | 4.26 | 366 / 0.63 / 0.32 |
| s1_lo0.2_r5.0_a0.3 | ok | yes | 0.611 | +0.0023 | +0.0003 | +0.0067 | 0.262 | 0.238 | 0.159* | 0.349* | 3.91 | 533 / 0.62 / 0.30 |
| s1_lo0.2_r8.0_a1.0 | ok | no | 1.014 | -0.0024 | -0.0021 | -0.0072 | 0.465 | 0.418 | 0.217 | 0.549 | 6.40 | 0 / 0.00 / 0.00 |
| s1_lo0.2_r8.0_a0.5 | ok | no | 0.681 | -0.0011 | -0.0017 | -0.0035 | 0.305 | 0.272 | 0.166* | 0.376* | 4.26 | 332 / 0.62 / 0.32 |
| s1_lo0.2_r8.0_a0.3 | ok | no | 0.576 | -0.0008 | -0.0022 | -0.0016 | 0.244 | 0.214 | 0.153* | 0.332* | 3.83 | 492 / 0.60 / 0.28 |
| s1_lo0.25_r5.0_a1.0 | ok | yes | 1.039 | +0.0000 | +0.0000 | +0.0000 | 0.487 | 0.445 | 0.223 | 0.553 | 6.47 | 0 / 0.00 / 0.00 |
| s1_lo0.25_r5.0_a0.5 | ok | yes | 0.759 | +0.0018 | +0.0001 | +0.0058 | 0.340 | 0.318 | 0.185* | 0.419* | 4.65 | 386 / 0.62 / 0.31 |
| s1_lo0.25_r5.0_a0.3 | ok | yes | 0.675 | +0.0026 | -0.0003 | +0.0090 | 0.290 | 0.261 | 0.185* | 0.386* | 4.38 | 568 / 0.61 / 0.29 |
| s1_lo0.25_r8.0_a1.0 | ok | no | 1.014 | -0.0024 | -0.0021 | -0.0072 | 0.465 | 0.418 | 0.217 | 0.549 | 6.40 | 0 / 0.00 / 0.00 |
| s1_lo0.25_r8.0_a0.5 | ok | no | 0.735 | -0.0008 | -0.0021 | -0.0020 | 0.319 | 0.285 | 0.178* | 0.416* | 4.69 | 351 / 0.60 / 0.30 |
| s1_lo0.25_r8.0_a0.3 | ok | yes | 0.655 | -0.0003 | -0.0027 | +0.0007 | 0.276 | 0.245 | 0.178* | 0.379* | 4.34 | 521 / 0.59 / 0.28 |


Reading stage 1:
- **α is the only lever that matters.** With α = 1 the method is the identity at r = 5. α = 0.5 and α = 0.3 cut fold-A |dn| by 35–50%.
- **tau_lo** barely matters between 0.10 and 0.20.
- **r = 8** lowers |dn| slightly, but it also lowers R@8 by 0.002–0.007 (0.007 at α = 1) and F1@4 by about 0.002 in all but one r = 8 config (lo 0.25, α 0.3: R@8 +0.0007, F1@4 −0.0027, objective 0.655). It does this by deleting real neighbouring arms, so the recall guard excludes it.

The three bases taken into stage 2 by the fixed rule were s1_lo0.1_r8.0_a0.3 (0.543), s1_lo0.15_r8.0_a0.3 (0.556) and s1_lo0.1_r5.0_a0.3 (0.566).

### Stage 1b: an extension outside the planned grid (4 configs, logged, not eligible for selection)
α below 0.3, at r = 5. I ran these because the α trend had not flattened at 0.3.

| config | rule | R@8 >= H9 | objective | dF1@8 | dF1@4 | dR@8 | A \|dn\| | A rest \|dn\| | flip_i2 \|dn\| | sleepy \|dn\| | sleepy ev/100 | low-score arms n / P@8 / P@4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1b_lo0.1_r5.0_a0.2 | ok | yes | 0.459 | +0.0026 | +0.0004 | +0.0070 | 0.207 | 0.181 | 0.146* | 0.252* | 3.01 | 648 / 0.61 / 0.29 |
| s1b_lo0.1_r5.0_a0.1 | ok | yes | 0.374 | +0.0037 | -0.0006 | +0.0129 | 0.169 | 0.141 | 0.146* | 0.205* | 2.51 | 921 / 0.59 / 0.27 |
| s1b_lo0.15_r5.0_a0.2 | ok | yes | 0.491 | +0.0029 | +0.0003 | +0.0086 | 0.219 | 0.188 | 0.134* | 0.272* | 3.23 | 669 / 0.60 / 0.28 |
| s1b_lo0.15_r5.0_a0.1 | ok | yes | 0.407 | +0.0039 | -0.0006 | +0.0144 | 0.185 | 0.156 | 0.146* | 0.222* | 2.72 | 936 / 0.57 / 0.27 |


### Stage 2 (66 configs)
The planned full stage-2 grid would have been 3 bases × 54 distinct configs = 162 configs, roughly 6 hours on the shared machine. So I ran:
- the full grid on the best base that passes the recall guard (s1_lo0.1_r5.0_a0.3): tau_birth {0.31, 0.35, 0.40} × (min_hits 1, or min_hits 2 × tau_instant {0.40, 0.50}) × max_age {0, 1, 2} × gate {12, 16}, which is 54 configs;
- tau_birth {0.31, 0.35} × max_age {0, 1, 2} at min_hits 1 and gate 16 on each of the two r = 8 bases, which is 12 configs.

Two notes on the grid:
- tau_instant only acts when min_hits = 2.
- With tau_birth = 0.40 and tau_instant = 0.40, every birth is confirmed immediately, so min_hits 1 and 2 give identical results. Those rows appear as duplicates in the log.

Stage-2 results:
- **24 configs fail ACCURACY** (`rule = fail`):
  - all 18 with tau_birth = 0.40 (R@8 −0.044 to −0.056, F1@8 −0.014 to −0.020);
  - the 6 with tau_birth = 0.35, min_hits 2 and tau_instant 0.50 (R@8 about −0.016, F1@8 about −0.007).
- **The other 18 tau_birth = 0.35 configs pass the rule but drop arms.** R@8 falls by 0.004 to 0.013, significant in every case, so the recall guard excludes them.
- **Among recall-safe configs, stage 2 differences are noise.** Objectives span 0.553–0.571.

The best rows are below. The full sorted list is in `logs/tables.md`.

Best configs that pass both the rule and the recall guard:

| config | rule | R@8 >= H9 | objective | dF1@8 | dF1@4 | dR@8 | A \|dn\| | A rest \|dn\| | flip_i2 \|dn\| | sleepy \|dn\| | sleepy ev/100 | low-score arms n / P@8 / P@4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s2_lo0.1_r5.0_a0.3_tb0.31_mh1_ti0.4_ma2_g16.0 | ok | yes | 0.553 | +0.0015 | +0.0004 | +0.0038 | 0.250 | 0.229 | 0.146* | 0.304* | 3.43 | 511 / 0.64 / 0.30 |
| s2_lo0.1_r5.0_a0.3_tb0.31_mh1_ti0.4_ma0_g12.0 | ok | yes | 0.557 | +0.0020 | +0.0000 | +0.0047 | 0.246 | 0.228 | 0.146* | 0.311* | 3.44 | 489 / 0.63 / 0.30 |
| s2_lo0.1_r5.0_a0.3_tb0.31_mh1_ti0.4_ma2_g12.0 | ok | yes | 0.558 | +0.0015 | +0.0002 | +0.0041 | 0.247 | 0.231 | 0.146* | 0.311* | 3.49 | 509 / 0.63 / 0.31 |
| s2_lo0.1_r5.0_a0.3_tb0.31_mh1_ti0.4_ma0_g16.0 | ok | yes | 0.558 | +0.0017 | +0.0004 | +0.0039 | 0.244 | 0.234 | 0.134* | 0.314* | 3.45 | 479 / 0.63 / 0.31 |
| s2_lo0.1_r5.0_a0.3_tb0.31_mh1_ti0.4_ma1_g16.0 | ok | yes | 0.566 | +0.0017 | +0.0004 | +0.0039 | 0.249 | 0.231 | 0.134* | 0.317* | 3.55 | 499 / 0.63 / 0.30 |
| s2_lo0.1_r5.0_a0.3_tb0.31_mh1_ti0.4_ma1_g12.0 | ok | yes | 0.571 | +0.0017 | +0.0001 | +0.0042 | 0.250 | 0.235 | 0.146* | 0.321* | 3.58 | 499 / 0.62 / 0.30 |

Best configs by the fixed rule alone (all fail the recall guard):

| config | rule | R@8 >= H9 | objective | dF1@8 | dF1@4 | dR@8 | A \|dn\| | A rest \|dn\| | flip_i2 \|dn\| | sleepy \|dn\| | sleepy ev/100 | low-score arms n / P@8 / P@4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s2_lo0.1_r5.0_a0.3_tb0.35_mh2_ti0.4_ma0_g12.0 | ok | no | 0.415 | -0.0034 | +0.0019 | -0.0109 | 0.191 | 0.175 | 0.223 | 0.224* | 2.56 | 420 / 0.62 / 0.32 |
| s2_lo0.1_r5.0_a0.3_tb0.35_mh2_ti0.4_ma0_g16.0 | ok | no | 0.421 | -0.0032 | +0.0020 | -0.0104 | 0.187 | 0.177 | 0.197 | 0.234* | 2.67 | 413 / 0.61 / 0.32 |
| s2_lo0.1_r5.0_a0.3_tb0.35_mh1_ti0.4_ma0_g12.0 | ok | no | 0.427 | -0.0014 | +0.0020 | -0.0057 | 0.172 | 0.157 | 0.153* | 0.255* | 2.93 | 420 / 0.62 / 0.32 |
| s2_lo0.1_r5.0_a0.3_tb0.35_mh1_ti0.4_ma0_g16.0 | ok | no | 0.427 | -0.0013 | +0.0022 | -0.0056 | 0.165 | 0.153 | 0.140* | 0.262* | 3.01 | 413 / 0.61 / 0.32 |

**Pure-rule winner, rejected:** `s2_lo0.1_r5.0_a0.3_tb0.35_mh2_ti0.4_ma0_g12.0`. It is the most stable config on the pseudo-video and on sleepy_t04A, but it gets there by dropping arms: fold-A R@8 −0.011 (significant). It also delays births: in its full evaluation, frame-0 F1@8 falls from 0.819 to 0.766, because min_hits = 2 holds back every arm on the first frame. And it does nothing on flip_i2 (|dn| +0.000). Its full numbers are in the variants table below.

## Chosen configuration (online / causal)
`{"tau_lo": 0.10, "r": 5.0, "alpha": 0.3, "tau_hi": 0.31, "tau_birth": 0.31, "tau_keep": 0.31, "tau_instant": 0.40 (inert), "min_hits": 1, "max_age": 2, "gate": 16.0, "final_nms": 5.0, "offline": false}`

This is `s2_lo0.1_r5.0_a0.3_tb0.31_mh1_ti0.4_ma2_g16.0`, objective 0.553 on fold A. In plain terms:
- H9's own threshold of 0.31 still decides births and output.
- A track already present is carried through dips in its proposal score, as long as the EMA (α 0.3) stays ≥ 0.31 and the curve matches within 16 crop px.
- Candidates are considered down to a score of 0.10.

## Final evaluation (harness `evaluate.py`, unchanged; all 160 pseudo sequences + all 6 clips; ref = raw H9)
Output file: `runs/chosen_online/harness_metrics.json`. Summary line:
`chosen_online | pseudo F1@8 0.8229 F1@4 0.6367 (f0 0.8193) |dn| 0.275 ev/100 4.84 detflk 3.60 dupblk 0.92 tipjit 1.72 | clips flip_i2 |dn| 0.146 ev 15.66; sleepy_t04A |dn| 0.304 ev 3.43; flip_i3_R1W1 |dn| 0.189 ev 17.30; flip_i9_R3W1 |dn| 0.176 ev 9.86; sleepy_t04B |dn| 0.487 ev 11.14; sleepy_t06C |dn| 0.417 ev 10.35 | ACCURACY ok STABILITY better (12 sig better / 0 sig worse of 14 vs h9)`

### Pseudo-video (method − H9, paired cluster bootstrap 95% CI by split_group_id; * = CI excludes 0)
| metric | H9 | byte_hyst | all 160 seq. | rest (82) | move (78) |
|---|---|---|---|---|---|
| F1@8 | 0.8210 | 0.8229 | +0.0019 [+0.0004, +0.0035]* | +0.0017 [−0.0003, +0.0038] | +0.0020 [−0.0002, +0.0043] |
| F1@4 | 0.6359 | 0.6367 | +0.0008 [−0.0004, +0.0021] | +0.0011 [−0.0007, +0.0031] | +0.0005 [−0.0011, +0.0019] |
| R@8 (recall) | 0.7543 | 0.7585 | +0.0042 [+0.0022, +0.0063]* | +0.0048* | +0.0036* |
| P@8 | 0.9007 | 0.8993 | −0.0014 [−0.0033, +0.0005] | −0.0024 [−0.0051, +0.0004] | −0.0004 |
| R@4 / P@4 | 0.5842 / 0.6976 | 0.5869 / 0.6958 | | | |
| \|dn\| | 0.530 | 0.275 | −0.255 [−0.288, −0.222]* | −0.248* (0.482 → 0.234) | −0.262* (0.582 → 0.319) |
| events / 100 arm-frames | 9.01 | 4.84 | −4.16 [−5.27, −3.33]* | −3.81* | −4.55* |
| split / merge per 100 | 1.72 / 1.76 | 0.90 / 0.96 | −0.82* / −0.80* | | |
| appear / vanish per 100 | 1.96 / 1.97 | 0.83 / 0.83 | −1.13* / −1.14* | | |
| jump per 100 | 1.59 | 1.32 | −0.27 [−0.49, −0.07]* | −0.26 (n.s.) | −0.29* |
| det-flicker per 100 GT-arm transitions | 5.84 | 3.60 | −2.24 [−2.82, −1.77]* | −2.01* | −2.48* |
| dup-blink per 100 | 0.94 | 0.92 | −0.02 [−0.13, +0.08] | n.s. | n.s. |
| tip-error jitter (px) | 1.671 | 1.717 | **+0.046 [+0.028, +0.070]*** (worse) | +0.038* | +0.053* |
| idsw (linker) per 100 matched transitions | 0.77 | 0.65 | −0.12 [−0.23, −0.03]* | | |
| own-id switches per 100 (idsw_own) | n/a | 0.77 | | | |
| frame-0 F1@8 | 0.8193 | 0.8193 | 0 (no birth delay) | | |

**Held-out fold B** (77 sequences, never used for selection; from the local scorer, which uses the same harness functions):
- F1@8 0.7984 → 0.8007 (+0.0023, CI −0.0001 to +0.0053); F1@4 +0.0013 (CI −0.0007 to +0.0031).
- R@8 +0.0047 (CI +0.0016 to +0.0083).
- |dn| 0.577 → 0.303 (−0.274, CI −0.325 to −0.230); events 10.33 → 5.53 per 100.

The gain on fold B is as large as on the tuning fold A (−0.237), so there is no sign of overfitting the selection.

**dup-blink is unchanged.** The blinking duplicate copy along already-detected arms is not removed, so the stability gain comes from other events. Only real arms carried through score dips (appear/vanish −58%) and the split/merge of real neighbouring arms (about −47%) improve.

### Real clips (method − H9, block bootstrap 95% CI, 20-transition (flip) / 30-transition (sleepy) blocks)
| clip | n arms H9 → ours | \|dn\| H9 → ours | Δ\|dn\| [CI] | events/100 H9 → ours | Δevents [CI] |
|---|---|---|---|---|---|
| flip_i2 | 6.70 → 6.80 | 0.223 → 0.146 | −0.076 [−0.135, −0.025]* | 15.88 → 15.66 | −0.22 [−1.40, +0.75] |
| sleepy_t04A | 10.54 → 10.57 | 0.553 → 0.304 | −0.249 [−0.285, −0.207]* | 6.47 → 3.43 | −3.04 [−3.61, −2.44]* |
| flip_i3_R1W1 | 6.79 → 6.95 | 0.270 → 0.189 | −0.082 [−0.132, −0.038]* | 18.53 → 17.30 | −1.23 [−2.80, +0.03] |
| flip_i9_R3W1 | 7.59 → 7.71 | 0.327 → 0.176 | −0.151 [−0.298, −0.038]* | 11.34 → 9.86 | −1.48 [−3.71, −0.16]* |
| sleepy_t04B | 7.94 → 8.15 | 0.720 → 0.487 | −0.232 [−0.296, −0.170]* | 14.19 → 11.14 | −3.05 [−4.07, −2.00]* |
| sleepy_t06C | 7.66 → 7.80 | 0.653 → 0.417 | −0.236 [−0.341, −0.156]* | 13.67 → 10.35 | −3.32 [−4.99, −2.05]* |

Event breakdown per 100 arm-frames, H9 → ours (* = CI excludes 0):

| clip | split | merge | appear | vanish | jump | residual tip jitter (src px) |
|---|---|---|---|---|---|---|
| flip_i2 | 0.10 → 0.19 | 0.00 → 0.09 | 2.09 → 1.50* | 2.28 → 1.69* | 11.41 → 12.19 (n.s.) | 5.76 → 5.91 (n.s.) |
| sleepy_t04A | 1.85 → 1.22* | 1.92 → 1.34* | 1.13 → 0.30* | 1.11 → 0.24* | 0.46 → 0.33* | 2.12 → 2.13 |
| flip_i3_R1W1 | 0.37 → 0.36* | 0.46 → 0.36 | 2.41 → 1.72* | 2.41 → 1.72* | 12.88 → 13.13 | 6.31 → 6.31 |
| flip_i9_R3W1 | 0.66 → 0.33* | 0.66 → 0.49 | 1.90 → 1.14* | 1.74 → 0.81* | **6.37 → 7.09*** | 6.11 → 6.34 (base +0.09*) |
| sleepy_t04B | 4.94 → 3.25* | 4.90 → 3.21* | 0 → 0 | 0.02 → 0 | 4.33 → 4.67 | **5.11 → 5.59*** |
| sleepy_t06C | 4.70 → 2.79* | 4.70 → 2.77* | 0.13 → 0.02* | 0.17 → 0.06* | **3.96 → 4.70*** | **5.44 → 5.70*** |

Track count drops and tracks get longer under the evaluation linker. On sleepy_t04A there are 211 tracks with mean length 30.0 for H9, against 113 tracks with mean length 56.1 for ours. On flip_i2 it is 74 tracks (mean 14.4) against 70 (mean 15.4).

**Where it gets worse.** On sleepy_t06C and flip_i9 the evaluation linker sees significantly more jumps, and residual tip jitter rises by 0.27–0.48 src px on sleepy_t04B and t06C. This is the cost of carrying an arm on a lower-scoring proposal: its tip is placed less precisely, so the linker sometimes calls the frame-to-frame change a jump instead of a vanish/appear.

### Low-score continuation (the open question in the spec)
- **Pseudo-video.** 1060 output arms (2.4% of all output arms) are emitted while their own proposal scored below 0.31.
  - Their precision is P@8 0.62 and P@4 0.32 (fold A 0.64 / 0.30, fold B 0.61 / 0.33).
  - That is well below H9's overall P@8 0.90 and P@4 0.70. So these arms are mostly the right arm but poorly localised.
  - They are few enough that pooled F1@4 does not move (+0.0008, n.s.). Pooled F1@8 rises, because they turn misses at 8 px into hits.
- **Clips.** Low-score arms make up 1.4% (flip_i2), 2.1% (sleepy_t04A), 2.2% (flip_i3), 2.1% (flip_i9), 4.4% (sleepy_t04B) and 3.9% (sleepy_t06C) of output arms.
- **Longest run a track is kept alive on low scores:**

  | data | max run | distribution of runs |
  |---|---|---|
  | pseudo-video | 4 frames | 908 × 1, 129 × 2, 20 × 3, 3 × 4 |
  | flip_i2 | 3 | |
  | sleepy_t04A | 3 | 109 × 1, 21 × 2, 4 × 3 |
  | flip_i3 | 2 | |
  | flip_i9 | 4 | |
  | sleepy_t04B | 3 | |
  | sleepy_t06C | 4 | |

  With α = 0.3 the EMA drops below 0.31 within a few low frames, so the method cannot keep a dead arm alive for long.

### Arm count, mode occupancy and freezing check (n / frac_at_mode / same-count fraction / identical-to-previous fraction)
| unit | H9 | byte_hyst |
|---|---|---|
| pseudo all | 8.40 / 0.676 / 0.600 / 0.000 | 8.46 / 0.733 / 0.764 / 0.000 |
| pseudo rest | 8.63 / 0.709 / 0.625 / 0.000 | 8.71 / 0.779 / 0.793 / 0.000 |
| pseudo move | 8.16 / 0.642 / 0.573 / 0.000 | 8.20 / 0.685 / 0.733 / 0.000 |
| flip_i2 | 6.70 / 0.836 / 0.835 / 0.000 | 6.80 / 0.862 / 0.892 / 0.000 |
| sleepy_t04A | 10.54 / 0.203 / 0.533 / 0.000 | 10.57 / 0.208 / 0.715 / 0.000 |
| flip_i3_R1W1 | 6.79 / 0.806 / 0.780 / 0.000 | 6.95 / 0.800 / 0.849 / 0.000 |
| flip_i9_R3W1 | 7.59 / 0.762 / 0.761 / 0.000 | 7.71 / 0.769 / 0.862 / 0.000 |
| sleepy_t04B | 7.94 / 0.453 / 0.421 / 0.000 | 8.15 / 0.460 / 0.569 / 0.000 |
| sleepy_t06C | 7.66 / 0.199 / 0.462 / 0.000 | 7.80 / 0.195 / 0.620 / 0.000 |

- **Counts are steadier.** The arm count never goes down and the count changes less often.
- **Nothing is frozen.** Every emitted curve is the current frame's own proposal, so no frame repeats the previous output exactly.
- **frac_at_mode on sleepy_t04A barely moves (0.20 → 0.21).** The count still drifts slowly over 600 s. Hysteresis removes frame-to-frame flicker, not slow drift.

### Variants evaluated in full (harness evaluate.py; Δ vs H9 with CI)
| variant | F1@8 | F1@4 | R@8 | P@8 | pseudo \|dn\| | tip jitter | flip_i2 \|dn\| / ev | sleepy_t04A \|dn\| / ev | harness verdict |
|---|---|---|---|---|---|---|---|---|---|
| **chosen, online** | +0.0019* | +0.0008 | +0.0042* | −0.0014 | 0.275 (−0.255*) | +0.046* | 0.146* / 15.66 | 0.304* / 3.43* | ok, better 12/0 of 14 |
| chosen, **offline** (fwd ∪ bwd) | +0.0042* | −0.0007 | +0.0146* | −0.0103* | 0.290 (−0.240*) | +0.100* | 0.140* / 16.22 | 0.302* / 3.41* | ok, better 12/0 of 14 |
| pure-rule winner (tb 0.35, min_hits 2, max_age 0, g 12) | −0.0025* | +0.0027* | −0.0099* | +0.0085* | 0.214 (−0.317*) | +0.019 | 0.223 / 15.99 | 0.224* / 2.56* | ok, better 10/0 of 14; frame-0 F1@8 0.766 |
| extension α 0.1 (max_age 1) | +0.0045* | −0.0009 | +0.0150* | −0.0101* | 0.194 (−0.337*) | +0.118* | 0.146* / 15.91 | 0.205* / 2.51* | ok, better 13/0 of 14 |

- **Offline mode is not worth it.** Taking the union of the two passes adds recall (+1.5 points) but costs about as much precision (−1.0 point). It is less stable than online on the pseudo-video (|dn| 0.290 vs 0.275) and doubles the tip jitter. A 32-frame retroactive birth does not pay off here.
- **The α 0.1 extension** is the most stable recall-safe point found: pseudo |dn| 0.194, sleepy_t04A 0.205. But it trades precision for recall (−1.0 / +1.5 points), its low-score runs reach 8 frames, and its tip jitter rises by 0.12 px. The pseudo-video cannot penalise persistence properly, because its GT arm count is constant and it has no real disappearances. I therefore did not adopt a value outside the planned grid. It is the next thing to try if a little precision can be traded.

## Cost
- **CPU only.** No GPU and no training. The method uses all 64 proposals' `score`, `ctrl` and `nms_m` from the cached internals.
- **Deployment change needed.** The predictor must export these internals; it currently returns only the kept polylines. The internals wrapper does export them, but runs eagerly (no CUDA graphs).
- **Latency.** Single-threaded on a heavily loaded machine (load 120–360 on 64 cores):
  - flip_i2: about 21 ms per frame, of which ICP is about 10 ms.
  - sleepy_t04A: about 39 ms per frame (13.7 candidates per frame at tau_lo 0.10), of which ICP is about 8 ms.
  - Offline mode costs about 1.7× the tracking time.
  - Memory per unit is negligible.
- **Sweep.** About 4 h of wall time on 24 worker processes: 94 configs + 4 full evaluations, about 2 minutes per config, dominated by scoring.
- **Val single-frame F1:** not applicable. The method does not change the per-frame model.

## Visuals (internal only; approved clips only)
- `viz/sleepy_t04A_worst30s.mp4` (4 fps) and `viz/flip_i2_worst30s.mp4` (8 fps), plus `viz/*_worst30s_sheet.jpg` contact sheets.
- **Window choice.** Each window is the contiguous 30-s span with the most H9 link events + |dn|: sleepy_t04A from t = 109 s, flip_i2 from t = 388.5 s (see `viz/windows.json`).
- **Layout.** Left panel: raw H9. Right panel: byte_hyst, coloured by its own track id. Dashed = an arm emitted on a low-score continuation.
- **sleepy_t04A.** The right panel holds the count where H9 flickers 12 ↔ 13 ↔ 14.
- **flip_i2.** The two panels mostly agree, because the flip events are fast motion and missing proposals, which this method cannot fix.

## Harness notes
No harness bug changes any number. Points to know:
1. **Output location.** `run_postproc.py` always writes to `harness/results/NAME/`, and `evaluate.py` caches reference units in `harness/results/_unitcache/`. I ran my own runner and called `evaluate.py` with `--out` in this folder. No new files appeared in `harness/results/_unitcache/` during my runs.
2. **README map size.** The README and `api.py` say the internal maps are 64×64 at stride 8. The cached `anchor_logit`, `tip_logit`, `support` and `centreline` are 80×80. This method does not use them.
3. **Rounding.** `dump_preds` rounds coordinates to 2 decimals. That causes tiny link differences between in-memory and written predictions: flip_i9 events 9.94 locally vs 9.86 in the harness. All numbers in this report come from the harness unless stated otherwise.
4. **Dead knobs.** tau_instant is inert when min_hits = 1, and min_hits is inert when tau_birth ≥ tau_instant. Some planned grid cells are therefore duplicates; this is documented in the log rather than treated as a bug.

## Failures and limits (logged, not hidden)
- **The first stage-1 launch was killed and restarted.** BLAS threads were not pinned before numpy was imported, which oversubscribed the CPU. Results did not change; only the timing did.
- **Stage 2 was trimmed.** It ran 66 of the 162 planned configs, for CPU budget reasons; details above.
- **The recall guard was added after seeing results.** It came from the task-level "do not drop arms" rule, not from the pre-registered selection rule. Both winners are reported.
- **Flip (fast motion) is not helped beyond count flicker.** Events per 100 on flip_i2 and flip_i3 are not significantly lower, and jumps rise on flip_i9. The diagnosis attributed flip events to missing seeds and real articulation, which a score-hysteresis method cannot fix by design. Gap emission, which belongs to the smooth_gap candidate, would be the matching tool.
- **Localisation jitter is slightly worse.** Low-score continuations are poorly localised (P@4 0.32).
- **The pseudo-video only partly tests this method.** Its move regime understates articulation, and its constant GT count favours persistence.

## Files
- `cand.py`: the post-processor (`process(frames, ctx, **kw)`). It is also usable with `harness/run_postproc.py --module cand.py --base h9 --internals`.
- `sweep.py`: runner, fold definition, staged sweep (`stage1`, `stage1b`, `stage2`, `one`).
- `final.py`: full evaluation.
- `render.py`: videos and contact sheets.
- `logs/`:
  - `stage1|stage1b|stage2.{jsonl,txt}`: every config with its full metrics;
  - `all_configs.tsv` and `tables.md`: all 94 configs;
  - `selftest.log`;
  - `final_*.log`.
- `runs/chosen_online/`:
  - `harness_metrics.json`: the authoritative result;
  - `preds_pseudo.json` and `preds_clips/`, with ids;
  - `meta.json`: per-arm score, EMA and low-run;
  - `local_metrics.json`: folds A, B and all;
  - `extras.json`.
- `runs/{chosen_offline, purerule_online, ext_alpha0.1_online, selftest_identity, test_s1_lo0.1_r5_a0.3}/`: the other runs (the test run's pseudo preds were deleted).
- `cache/motions.pkl`: per-unit ICP motions, independent of the config.
- `cache/ref_units*.pkl`: H9 reference units.

Reproduce: `PY final.py --name chosen_online --kw '{"tau_lo":0.1,"r":5.0,"alpha":0.3,"tau_hi":0.31,"tau_keep":0.31,"tau_instant":0.4,"tau_birth":0.31,"min_hits":1,"max_age":2,"gate":16.0}'`. Here PY is `$PY`. The command writes predictions and then runs `harness/evaluate.py --method chosen_online --preds_pseudo runs/chosen_online/preds_pseudo.json --preds_clips runs/chosen_online/preds_clips --out runs/chosen_online/harness_metrics.json`.
