# ens_vote: cross-model existence vote (H9 score fused with matched D4 score)

2026-11-26. Post-hoc, single-frame and causal. It uses only cached internals and trains nothing.

**Verdict: mixed.**
- **Alone, it is an accuracy gain and a narrow stability gain.**
  - Pseudo F1@8 rises by 0.009 (CI excludes 0); val F1@8 by 0.007 (CI excludes 0).
  - On the resting star it does what the spec predicted: appear+vanish events on sleepy_t04A drop by 48%.
  - It does not lower |dn| or the total event rate on 5 of 6 clips. Splits and merges, the largest event class at rest, are untouched, and pseudo dup-blink gets worse.
- **Stacked under byte_hyst, it improves over byte_hyst alone,** at the cost of running D4 as well.
  - Accuracy: +0.009 F1@8 on the pseudo-video (CI excludes 0).
  - Approved clips: |dn| is lower on sleepy_t04A (-0.077, CI excludes 0) and on flip_i2 (-0.025, CI includes 0), but the internal flip_i3 clip gets worse (+0.038, CI excludes 0).

## What was implemented (`cand.py`)

The candidate follows the spec. For each frame:

1. **H9 candidates:** proposals with score >= 0.05, then symmetric greedy NMS at 5 px. This uses H9's own cached `nms_m`, so it reproduces the built-in NMS.
2. **D4 candidates:** the same rule, with D4's own `nms_m` and radius (5 px, from `fused/distill/best/config.json`).
3. **Matching:** Hungarian matching of H9 to D4 candidates. The cost is the symmetric mean-NN Chamfer on 32-sample curves, with a gate m.
4. **Normalised score:** z = logit(clip(s)) − logit(tau), with tau = 0.31 for H9 and 0.24 for D4.
5. **Fused score:** z_f = w·z_H9 + (1−w)·z_D4. If an H9 candidate has no D4 match, z_D4 = z_miss.
6. **D4-only candidates** (optional, `add_d4`): z_f = (1−w)·z_D4 + w·z_miss.
7. **Keep:** z_f >= theta, then symmetric NMS at 5 px in z_f order.
8. **Geometry:** the H9 curve by default. With `geom='avg'`, the matched H9 and D4 control points are averaged when their Chamfer is under 4 px.

The D4 internals come from `harness/cache/d4/*_internals.npz`, looked up by uid. A missing uid raises an error.

**Exposed for stacking:** `fused_candidates(frame)` / `fused_score(frame)`.

**Stacking adapter (`stack.py`).** It runs byte_hyst on the fused candidate set:
- Each candidate's score becomes sigmoid(z_f + logit 0.31), so byte_hyst's tau = 0.31 corresponds to z_f = 0.
- Every byte_hyst threshold is then shifted by theta on the logit scale.
- byte_hyst's code is a frozen copy, `byte_hyst_snapshot.py` (sha256 1d41608d0547c518…, identical to `../cand_byte_hyst/cand.py` at 16:47).

**Self-tests:**
- `test_identity.py`: w = 1, theta = 0 reproduces raw H9 on 0 of 2790 differing frames. My Chamfer matches the built-in `nms_m` to within 0.06 px.
- `test_stack.py`: the stack with the raw H9 ensemble reproduces byte_hyst on raw H9 (0 of 759 frames differ).

## Tuning (all 95 configurations logged)

Every configuration is in `sweep/all_configs.jsonl` and `sweep/all_configs.tsv`. Each row has:
- fold A and fold B pseudo F1@8, F1@4, P, R, |dn|, events, dup-blink;
- harness clip metrics on flip_i2 and sleepy_t04A.

**Folds.** The harness has no "fold A", so I defined one in `folds.json`:
- Pseudo sequences are split by `split_group_id`. Groups are taken largest first and each goes to the smaller fold.
- This gives 80/80 sequences: A has 43 rest and 37 move, B has 39 rest and 41 move.
- Fold B and the 4 extra clips were never used for selection.

**Selection rule (spec):** take the highest fold-A F1@8 among configurations with F1@4 >= H9 − 0.003 = 0.6459.

### 1. Reference rows (`sweep/ref.jsonl`)

| config | fold-A F1@8 / F1@4 | flip_i2 \|dn\| / events | sleepy_t04A \|dn\| / events |
|---|---|---|---|
| raw H9 (w = 1) | 0.8128 / 0.6489 | 0.223 / 15.9 | 0.553 / 6.47 (matches the harness exactly) |
| D4 score only (w = 0, H9 candidate set) | 0.7871 / 0.6198 | 0.497 / 21.0 | 0.437 / 6.44 |

### 2. Spec grid (`sweep/sweep.jsonl`, 72 configurations)

The grid was w {0.5, 0.65, 0.8} × theta {−0.3, 0, 0.3} × z_miss {−2, −4} × add_d4 {F, T} × m {6, 8}.

- **`add_d4` had no effect in any of the 72 rows.** D4-only candidates with z_D4 > 0 do occur (0.49 per frame on sleepy_t04A, 0.24 on flip_i2), but 0 of them survive theta and NMS. Even at w = 0.5, z_f = 0.5·z_D4 − 1 needs z_D4 >= 1.4.
- **theta = 0.3** cuts recall (fold-A R@8 0.65 against 0.74). F1@8 falls to 0.77–0.78, and sleepy appear+vanish rises from 2.2 to about 6.
- **theta = −0.3** raises recall (0.75–0.78) and F1@8 (up to 0.8183), but F1@4 falls to 0.636–0.643, which fails the rule. It roughly doubles dup-blink (0.77 → 1.4–1.8). It gives the best clip stability: at w = 0.8, z_miss = −2, m = 8, sleepy_t04A is 0.487 / 5.33 and flip_i2 0.146.
- **theta = 0:** stability is close to raw H9.
  - Best eligible row: w = 0.8, z_miss = −2, m = 8, geom h9.
  - Fold A 0.8143 / 0.6537; sleepy_t04A 0.563 / 6.25; flip_i2 0.210 / 15.8.
  - This is the **spec-grid pick** (`results/ens_vote_specgrid`).
- **m = 8 beat m = 6** for F1@8 in almost every cell. z_miss = −2 was at least as good as −4.

### 3. Extension (logged as such, `sweep/ext.jsonl` and `sweep/ext2.jsonl`, 21 configurations)

I added these because the spec grid steps theta too coarsely (0.3 apart) to place the threshold inside the eligibility band.

The extension grid was w {0.7, 0.8, 0.9} × theta {−0.2, −0.1, 0.1} × z_miss {−1, −2}, with m = 8, plus three geom = avg rows (w = 0.8 at theta 0, −0.3 and −0.1).

| config | fold-A F1@8 / F1@4 | notes |
|---|---|---|
| w 0.8, theta −0.1, z_miss −2, h9 | 0.8177 / 0.6501 | |
| w 0.8, theta 0, z_miss −2, avg | 0.8176 / 0.6525 | |
| **w 0.8, theta −0.1, z_miss −2, m 8, avg** | **0.8207 / 0.6492** | top by the rule: **chosen** |
| theta −0.2 rows | 0.817–0.819 / 0.640–0.646 | ineligible |

**Chosen configuration (`results/ens_vote`):** `{"w":0.8,"theta":-0.1,"z_miss":-2,"add_d4":false,"m":8,"geom":"avg"}`

| config | fold-B F1@8 / F1@4 | fold-B \|dn\| / events |
|---|---|---|
| raw H9 | 0.8288 / 0.6236 | 0.535 / 8.92 |
| chosen | 0.8391 / 0.6345 | 0.504 / 8.84 |

### 4. Stacking configurations

| run | byte_hyst config |
|---|---|
| `byte_hyst_ref` | tau_lo 0.2, r 5, alpha 0.3 |
| `byte_hyst_ref_lo01` | tau_lo 0.1, r 5, alpha 0.3 (`test_s1_lo0.1_r5_a0.3`, the byte_hyst agent's tested config at 18:00) |
| `ens_vote_byte_hyst` | chosen ens_vote + tau_lo 0.2 config |
| `ens_vote_byte_hyst_lo01` | chosen ens_vote + tau_lo 0.1 config |

- No byte_hyst parameters were re-tuned for the stack.
- byte_hyst's own stage 2 (min_hits 2 and others) was still running, so the "best byte_hyst" may change.

## Results (harness `evaluate.py`; vs raw H9; paired bootstrap 95% CIs; * = CI excludes 0)

### Pseudo-video (160 sequences)

| metric | H9 | ens_vote (chosen) | byte_hyst (lo 0.1) | ens_vote + byte_hyst (lo 0.1) |
|---|---|---|---|---|
| F1@8 | 0.8210 | **0.8302** (+0.0092 [+0.0049, +0.0143]*) | 0.8229 (+0.0019*) | **0.8323** (+0.0113 [+0.0071, +0.0169]*) |
| F1@4 | 0.636 | 0.6416 (+0.0057 [−0.0017, +0.0137]) | 0.6367 (+0.0008) | 0.6419 (+0.0060 [−0.0016, +0.0142]) |
| R@8 / P@8 | 0.754 / 0.901 | 0.769* / 0.902 | 0.759* / 0.899 | 0.774* / 0.900 |
| \|dn\| | 0.530 | 0.505 (−0.025 [−0.065, +0.011]) | 0.275* | **0.260** (−0.270*) |
| events/100 | 9.01 | 8.79 (−0.22, n.s.) | 4.82* | **4.81*** |
| appear+vanish/100 | 3.93 | 3.56 (n.s.) | 1.65* | 1.41* |
| dup-blink/100 | 0.94 | 1.30 (+0.36*) | 0.92 | 1.14 (+0.20) |
| jump/100 | 1.59 | 1.81 (+0.21*) | 1.34* | 1.51 |
| tip-error jitter (px) | 1.67 | 1.57 (−0.10*) | 1.72 | 1.62 |

- **By regime:** ens_vote alone gains F1@8 +0.006* at rest and +0.013* in motion. |dn| does not change significantly in either regime.
- **Arm count:** ens_vote does not win stability by dropping arms. Recall rises in every configuration with theta <= 0, and the arm count rises.
- **Harness verdicts:**
  - ens_vote: `ACCURACY ok, STABILITY better (2 sig better / 0 sig worse of 14)`.
  - Stack with lo 0.1: `ACCURACY ok, STABILITY better (10 / 0 of 14)`.
  - byte_hyst alone with lo 0.1: `(13 / 0 of 14)`.

### Real clips, |dn| / events per 100 arm-frames (* = CI vs H9 excludes 0)

| clip | H9 | ens_vote | byte_hyst lo 0.1 | ens_vote + byte_hyst lo 0.1 |
|---|---|---|---|---|
| flip_i2 | 0.223 / 15.9 | 0.210 / 15.7 | 0.134* / 15.7 | **0.108*** / 15.9 |
| sleepy_t04A | 0.553 / 6.47 | 0.501 / 5.74 (appear −0.59*, vanish −0.48*) | 0.317* / 3.55* | **0.240*** / **3.04*** |
| flip_i3 (int.) | 0.270 / 18.5 | 0.277 / 17.9 | 0.201* / 17.2* | 0.239 / 17.4 |
| flip_i9 (int.) | 0.327 / 11.3 | 0.289 / 10.9 | 0.176* / 9.86* | 0.176* / 10.4 |
| sleepy_t04B (int.) | 0.720 / 14.2 | 0.756 / 14.7 | 0.487* / 10.9* | 0.494* / 10.7* |
| sleepy_t06C (int.) | 0.653 / 13.7 | **0.556*** / **12.3*** (split/merge −0.8 / −0.7*) | 0.415* / 10.4* | 0.404* / 10.1* |

- **Arms per frame on sleepy_t04A:** H9 10.5, ens_vote 10.9, stack 11.0, D4 11.6.
- **flip_i2 tip residual:** ens_vote is +0.54 src px worse (CI excludes 0); the other clips show no significant change.

**Stack vs byte_hyst alone** (`compare.py`, paired, same harness functions; files `results/ens_vote_byte_hyst*/vs_*.txt`):

| comparison | tau_lo 0.1 | tau_lo 0.2 |
|---|---|---|
| pseudo F1@8 | +0.0094* | +0.0091* |
| pseudo R@8 | +0.016* | |
| pseudo \|dn\| | −0.015 (n.s.) | −0.022 (n.s.) |
| pseudo dup-blink | +0.22* | +0.23* |
| sleepy_t04A \|dn\| | −0.077* | −0.055* |
| sleepy_t04A events | −0.51* | −0.53* |
| flip_i2 \|dn\| | −0.025 (n.s.) | −0.038* |
| flip_i3 \|dn\| | **+0.038*** | +0.075 (CI edge 0) |
| flip_i9, sleepy_t04B, sleepy_t06C | n.s. | n.s. |

### Val single frame (478 real crops, harness `score.py`)

Files: `val/val_preds_*.json`, `val/score_chosen.json`, `val/val_boot.json`.

| | F1@8 | F1@4 | R@8 | arms/crop |
|---|---|---|---|---|
| H9 (harness cache) | 0.8217 | 0.6373 | 0.756 | 8.43 |
| ens_vote chosen | **0.8288** (+0.0071 [+0.0025, +0.0128]*) | 0.6433 (+0.0060 [−0.0002, +0.0124]) | 0.767 | 8.55 |
| ens_vote spec-grid pick | 0.8238 (+0.0021, n.s.) | 0.6418 (+0.0045*) | | |

The pseudo-video is built from 160 val crops, and fold A was used for tuning. On the 303 val crops whose groups are outside fold A, F1@8 / F1@4 are:
- raw H9: 0.8065 / 0.6153;
- chosen: 0.8121 / 0.6241.

The single-frame gain matches the spec's prediction (+0.003 to +0.01).

## Mechanism check (`diag_noise.py`, `diag_noise.json`)

The spec assumed that fusing the two scores would lower their frame-to-frame variance. That assumption only partly holds:
- **Correlated scores.** On candidates matched between the models, z_H9 and z_D4 have a frame-level correlation of 0.71 on sleepy_t04A and 0.86 on flip_i2.
- **Smaller score changes.** With fusion, the median |Δz| of persistent candidates falls from 0.078 to 0.06–0.07.
- **More threshold crossings at rest.** Crossings of theta per transition among persistent candidates *rise* from 0.60 to 0.62–0.74 (w = 0.8 → 0.5). D4 alone gives 0.82.

What fusion actually does is turn on arms that H9 under-scores and D4 holds; this is what cuts appear/vanish on sleepy. The blinking neighbouring copies are a split/merge problem, and fusion leaves them unchanged. Hysteresis is still required for those.

## Cost

- **Inference:** H9 + D4 per frame. From the existing benchmarks on an A6000 (`fused/distill/runs/bench_d4best_*.json`, `fused/distill/LEDGER.md`):
  - D4 adds 8.6 ms per crop at batch 1 (p50). H9 alone is about 17 ms (59 crops/s) on a quiet GPU, so this is about +50% latency.
  - At batch 32, D4 runs at about 200 crops/s against H9's 85, so combined throughput falls from about 85 to about 60 crops/s (−30%).
  - GPU memory rises by D4's 57 MB of weights plus activations.
- **Post-processing:** 25–37 ms per frame on one CPU core, measured with the machine at load average about 220 on 64 cores. This is unoptimised NumPy; the pairwise 32×32-point Chamfer between about 15 H9 and about 16 D4 candidates dominates, and it would run in under 1 ms on GPU.
- **GPU-hours:** no training; 0 GPU-hours.

## Deviations and notes

- **Fold A** was not defined anywhere, so I defined it in `folds.json`. It is not the same split byte_hyst uses (byte_hyst: sha1('foldA' + group) parity, 83/77).
- **Extension grid.** I went beyond the spec grid with 21 extra configurations (finer theta, z_miss −1, w 0.7/0.9, and geom avg on more rows). The chosen configuration comes from that extension. The spec-grid pick is reported alongside it (`results/ens_vote_specgrid`, `results/ens_vote_w08_tm01`).
- **Local runner instead of `run_postproc.py`.** `run_postproc.py` writes to `harness/results/NAME`, which is outside my write area. `run_local.py` reuses its `_init`/`_run` functions and writes into this folder; it calls the unchanged `evaluate.py` with `--out` here. The reference unit caches already existed, so nothing was written to the harness.
- **Comparing two non-reference methods.** `evaluate.py --ref` can only read `harness/cache/<ref>`, so it cannot compare two candidates. `compare.py` does that pairing with the same harness functions.
- **Stacking used byte_hyst's tested stage-1 configuration,** not a final one; their stage 2 was still running.
- **tube_hmm** is not stacked here. `fused_candidates()` / `stack.adapt()` give it the same entry point.
- **No harness bug found.** One caveat for other agents: `evaluate.pseudo_summary` would fail if a prediction entry carried extra dict-valued fields, but `dump_preds` strips them.

## Files

All paths are relative to this folder.

- **Code:**
  - `cand.py` (method), `stack.py` (+ byte_hyst), `byte_hyst_snapshot.py`;
  - `sweep.py`, `val_eval.py`, `val_boot.py`, `run_local.py`, `compare.py`, `report.py`;
  - `diag_noise.py`, `render.py`, `test_identity.py`, `test_stack.py`, `tab.py`.
- **Results:** `results/<run>/{metrics.json, report.txt, summary.txt, preds_pseudo.json, preds_clips/}` for these runs:
  - `ens_vote` (chosen), `ens_vote_specgrid`, `ens_vote_w08_tm01`;
  - `byte_hyst_ref`, `byte_hyst_ref_lo01`;
  - `ens_vote_byte_hyst`, `ens_vote_byte_hyst_lo01`.
- **Visuals (internal use; approved clips only):** `viz/{flip_i2,sleepy_t04A}_{ens_vote,ens_vote_byte_hyst_lo01}.mp4` and `_sheet.jpg`.
  - Raw H9 is on the left, the method on the right. Cyan arms are linked to the previous frame; magenta arms are in an event.
  - The windows are the 30 s with the most H9 events (`viz/window_*.json`): flip_i2 389–418.5 s, sleepy_t04A 110–139 s.
  - In those windows, H9 events + |dn| fall from 98 to 95 (ens_vote) and 88 (stack) on flip_i2, and from 65 to 51 and 30 on sleepy_t04A.
- **Eval commands:**
  - `PY run_local.py --module cand.py --name ens_vote --internals --kwargs '{"w":0.8,"theta":-0.1,"z_miss":-2.0,"add_d4":false,"m":8.0,"geom":"avg"}'`
  - `PY run_local.py --module stack.py --name ens_vote_byte_hyst_lo01 --internals --kwargs '{"ens":{...as above...},"hyst":{"tau_lo":0.1,"r":5.0,"alpha":0.3}}'`
