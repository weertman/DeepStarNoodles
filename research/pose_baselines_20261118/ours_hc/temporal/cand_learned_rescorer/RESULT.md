# Learned temporal rescorer for H9 (candidate `learned_rescorer`), 2026-11-26

**Verdict: it helps.** I chose a causal configuration that uses only H9's own cached outputs (no D4), called `B_causal_nod4_hyst0.2`. Compared with raw H9:

- **Stability:** count flicker |dn| falls from 0.530 to 0.265 on the pseudo-video, and link events from 9.0 to 4.7 per 100 arm-frames.
- **Resting clip:** on sleepy_t04A, |dn| falls from 0.553 to 0.204 and events from 6.5 to 2.4.
- **Accuracy:** F1@8 and F1@4 on the pseudo-video stay within noise of H9 (point estimates slightly higher), and recall goes up, so no arms are dropped.
- **Other clips:** 5 of the 6 real clips improve with a CI that excludes 0. flip_i3 is flat, and no metric in the verdict set gets worse.

Most of the stability comes from temporal smoothing of the score plus hysteresis. A hand-set rule (EMA of the score plus hysteresis) gets similar |dn|, but it makes the duplicate-blink rate worse with a CI that excludes 0, and it costs F1@4. The learned model avoids both. Details are below.

## What was built (all in this folder)

| file | role |
|---|---|
| `build_pseudo_train.py` | Route A training video: a thin wrapper that calls `harness/build_pseudo.py` functions unchanged on **train** crops. Seed 20261127, 200 seq × 16 frames, same regimes and nuisances, output `pseudo_train/`. `build_pseudo` has no split argument. |
| `cache_train.py` | H9 + D4 outputs and internals on `pseudo_train/`, using the harness `cache_models.py` logic and the frozen DiagPredictor. Output `cache/{h9,d4}/`. |
| `features.py` | Candidates and features plus LINK. No ground truth is used. |
| `build_feats.py` | Feature tables in `feats/` for val pseudo, train pseudo, clips and real val. |
| `train.py` | Labels, model and theta. **This is the only file that reads GT.** |
| `cand.py` | The harness post-processor (`process()`). |
| `apply.py` | A fast tuning path over the feature tables. It agrees with `cand.py`: flip_i2 is identical to 0.01 px, and other clips differ by at most 0.003 in \|dn\| because the tables store features as float32. |
| `val_single.py` | Real-val single-frame check. |
| `shift.py` | Route A score-shift check. |
| `make_ema_ablation.py` | Non-learned ablation models. |
| `summarize.py` | Writes `results/tuning_log.tsv`. |
| `timing.py` | Per-frame latency. |
| `viz.py` | Side-by-side videos and contact sheets. |
| `selftest_identity.py` | Identity self-test (see Implementation notes). |

**Candidates** are H9 proposals with score >= 0.08 that survive symmetric NMS at 5 px (the CPU copy of the built-in NMS). That gives 13.2 per frame on the pseudo-video and 11.5 on the clips. NMS runs in score order, so every arm H9 keeps is a candidate. The self-test (p = score, theta = 0.31) reproduces raw H9 on 5118 of 5120 pseudo frames. The 2 mismatches come from fp16 `nms_m` exactly at the 5 px boundary and from a three-way tie in score order.

**Features** (`features.COLS`):
- **sf, single frame:** score, logit, hv, ptype, rank among candidates, nearest higher-scored candidate distances (nms_m in both directions, and the symmetric distance) and its score, arc length, total turning, support / centreline / anchor_logit / tip_logit along the curve, min centreline, tip_logit at the tip, base and tip distance to the kept-arm centre (in px and relative to median arm length), n_kept, n_cand. `s2` does not exist: H9 is score_mode o2o.
- **d4, cross-model:** best D4 candidate by Chamfer, with its score, logit margin over D4's tau (my "z"), D4 keep flag, and the max D4 score within 8 px.
- **tc, causal temporal:** linked score at t-1 and t-2 (-1 if unlinked), link cost, track age (capped at 8), EMA score (alpha 0.5), presence and kept-presence fractions over the last 5 frames, mean linked score over the last 5, and history available.
- **to, offline:** the same quantities looking forward.

**LINK** was my own implementation, because the `LINK` and `ens_vote` modules named in the spec do not exist in `temporal/`:
- Candidates are mapped to source px through the detector crop.
- Consecutive frames are aligned with the harness ICP on kept arms.
- Transforms are composed for t → t+k, k = 1..5.
- Candidates are matched by Hungarian assignment on symmetric Chamfer, gated at 16 crop px.
- Clip detection gaps break the runs.

**Labels** come from `train.py` only:
- y8: a greedy one-to-one Chamfer match at ≤ 8 px, ordered by H9 score, with predictions resampled every 2 px as in the paper matcher.
- y4: the same at 4 px.

**Model**
- `HistGradientBoostingClassifier(max_depth=4, lr=0.05, max_iter<=300)`.
- Early stopping on a 10% holdout grouped by split_group_id: log loss checked every 10 iterations, patience 3, then a refit at the best iteration. All models stopped at 60–170 iterations.

**Decision**
- Keep a candidate if p >= theta, then apply symmetric NMS at 5 px ordered by p.
- theta maximises F1@8 subject to F1@4 >= raw H9's F1@4 on the training data. The grid is 0.06–0.89 in steps of 0.01.
- Optional causal **hysteresis** in place of byte_hyst, which does not exist here: a candidate is also kept if p >= theta − delta and it is linked to a candidate kept at t−1. theta is re-chosen with the hysteresis active.

## Training routes

**Route A** trains on the train-crop pseudo-video: 200 × 16 frames, 43.8k candidates.

There is a strong shift. H9 has fitted these crops:

| | H9 F1@8 | H9 F1@4 | kept/frame | GT arms/frame |
|---|---|---|---|---|
| train pseudo | 0.915 | 0.810 | 10.1 | 11.4 |
| val pseudo | 0.821 | 0.636 | 8.4 | 10.0 |

The fraction of candidates that are positive, by H9 score bin (`results/shift.json`):

| H9 score | 0.25–0.31 | 0.31–0.35 | 0.35–0.45 |
|---|---|---|---|
| train | 0.61 | 0.80 | 0.93 |
| val | 0.44 | 0.59 | 0.80 |

As a result, Route A models are over-confident on val. In the reliability curve on val pseudo, p 0.5–0.6 is positive only 40% of the time. They keep too many arms, so recall rises by about 0.03 but F1@4 drops by about 0.01. Every Route A config with the spec's theta rule gets a harness `LOSS(F1@4)`.

**Route B** uses 2-fold cross-fitting on the val pseudo-video, with folds by split_group_id:
- Each fold model is trained on one fold, with theta chosen by a 3-fold grouped OOF inside that fold, and predicts the other fold. Those out-of-fold predictions are what the harness scores.
- The clip model is trained on all val pseudo, with theta chosen on the 2-fold OOF.
- Route B is well calibrated: in the OOF reliability curve, p 0.3–0.4 is positive 0.33 of the time and p 0.5–0.6 0.60 of the time.

## Tuning log (every configuration; harness `evaluate.py`; * = paired-bootstrap CI vs H9 excludes 0, either direction)

Columns 2–9 are pseudo-video metrics. Clip cells are \|dn\| / events per 100 arm-frames / mean arm count. The full table is `results/tuning_log.tsv`, and each config's metrics are in `results/<config>/metrics.json`.

| config | F1@8 | F1@4 | R@8 | \|dn\| | ev/100 | spl+mrg | detflk | dupblk | flip_i2 | sleepy_t04A | flip_i3 | flip_i9 | sleepy_t04B | sleepy_t06C | harness verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw H9 | 0.8210 | 0.6359 | 0.7543 | 0.530 | 9.01 | 3.48 | 5.84 | 0.94 | 0.223/15.9/6.70 | 0.553/6.5/10.54 | 0.270/18.5/6.79 | 0.327/11.3/7.59 | 0.720/14.2/7.94 | 0.653/13.7/7.66 | – |
| raw D4 (context) | 0.8072 | 0.6068* | 0.7627 | 0.562 | 9.11 | 3.99 | 5.16 | 1.56 | 0.497*/23.4*/6.98 | 0.444*/4.6*/11.64 | 0.591*/23.8*/7.55 | 0.415/13.3*/7.61 | 0.708/12.7/8.07 | 0.709/15.2/8.24 | LOSS(F1@4) worse |
| A_sf | 0.8252 | 0.6236* | 0.7925 | 0.505 | 8.92 | 4.37 | 5.43 | 1.52 | 0.146*/15.9/6.84 | 0.534/6.2/10.73 | 0.214/17.9/6.97 | 0.258/10.7/7.79 | 0.811*/14.5/8.66 | 0.635/13.7/8.00 | LOSS(F1@4) mixed |
| A_sf_d4 | 0.8270* | 0.6268* | 0.7877 | 0.479* | 8.43 | 4.02 | 5.32 | 1.32 | 0.134*/15.9/6.82 | 0.526/5.8*/10.67 | 0.195/17.6/6.94 | 0.258/10.4/7.77 | 0.750/14.0/8.42 | 0.578*/12.7*/7.89 | LOSS(F1@4) better |
| A_causal | 0.8279* | 0.6278* | 0.7873 | 0.399* | 7.23* | 3.32 | 4.76 | 1.22 | 0.083*/16.2/6.83 | 0.386*/4.1*/10.62 | 0.208/17.7/6.92 | 0.233/10.4/7.76 | 0.673/13.1/8.40 | 0.521*/11.5*/7.84 | LOSS(F1@4) better |
| A_causal_nod4 | 0.8268* | 0.6271* | 0.7861 | 0.412* | 7.57* | 3.41 | 4.92 | 1.25 | 0.108*/16.1/6.84 | 0.409*/4.5*/10.54 | 0.189/17.4/6.93 | 0.245/10.6/7.81 | 0.718/13.1/8.58 | 0.524*/11.7*/7.87 | LOSS(F1@4) better |
| A_offline | 0.8283* | 0.6265* | 0.7920 | 0.374* | 6.66* | 3.20 | 4.53 | 1.25 | 0.108*/15.8/6.82 | 0.342*/3.9*/10.70 | 0.176*/17.1/6.94 | 0.214/10.2/7.81 | 0.634*/11.9*/8.63 | 0.477*/10.8*/7.94 | LOSS(F1@4) better |
| A_offline theta 0.65 (override, picked on val pseudo) | 0.8279* | 0.6324 | 0.7741 | 0.330* | 6.01* | 2.54 | 4.38 | 0.83 | 0.134*/15.7/6.80 | 0.304*/3.4*/10.31 | 0.189*/17.1/6.88 | 0.233/10.0/7.74 | 0.601*/11.6*/8.11 | 0.484*/10.2*/7.72 | ok better |
| A_offline theta 0.72 (override, picked on val pseudo) | 0.8260* | 0.6356 | 0.7619 | 0.319* | 5.67* | 2.34 | 4.25 | 0.64 | 0.146*/15.4/6.79 | 0.279*/3.1*/10.09 | 0.151*/16.6/6.85 | 0.195/9.7*/7.69 | 0.584*/11.4*/7.85 | 0.397*/9.4*/7.57 | ok better |
| B_sf | 0.8225 | 0.6367 | 0.7575 | 0.504 | 8.58 | 3.53 | 5.48 | 1.06 | 0.185/15.6/6.75 | 0.444*/5.1*/10.34 | 0.201/17.1*/6.83 | 0.208*/10.2*/7.66 | 0.743/15.7/7.82 | 0.553*/12.2*/7.71 | ok better |
| B_sf_d4 | 0.8232 | 0.6387 | 0.7552 | 0.497 | 8.47 | 3.55 | 5.14 | 1.09 | 0.185/15.8/6.77 | 0.457*/5.1*/10.78 | 0.283/17.4/6.87 | 0.195*/10.0*/7.66 | 0.710/14.5/8.26 | 0.551*/12.5*/7.78 | ok better |
| B_causal | 0.8224 | 0.6398 | 0.7512 | 0.429* | 7.41* | 3.04 | 4.61 | 0.95 | 0.159*/15.5/6.77 | 0.379*/4.4*/10.75 | 0.258/17.2/6.91 | 0.195/9.7*/7.66 | 0.664/13.6/8.29 | 0.504*/11.2*/7.84 | ok better |
| B_causal_nod4 | 0.8220 | 0.6373 | 0.7558 | 0.432* | 7.24* | 3.01 | 4.76 | 0.92 | 0.127*/15.9/6.77 | 0.331*/3.9*/10.38 | 0.176*/17.2/6.88 | 0.176*/9.8*/7.69 | 0.696/14.3/7.90 | 0.484*/10.8*/7.74 | ok better |
| B_offline | 0.8276* | 0.6377 | 0.7687 | 0.426* | 7.34* | 3.30 | 4.63 | 1.18 | 0.185/15.7/6.77 | 0.356*/4.0*/10.74 | 0.208/16.9/6.92 | 0.195*/9.7*/7.66 | 0.659/12.8/8.35 | 0.444*/10.1*/7.83 | ok better |
| B_causal_hyst0.05 | 0.8225 | 0.6411* | 0.7480 | 0.363* | 6.27* | 2.52 | 4.21 | 0.77 | 0.172*/15.6/6.77 | 0.332*/3.7*/10.79 | 0.245/17.0/6.92 | 0.208/9.8*/7.64 | 0.651/13.1/8.31 | 0.508*/11.0*/7.84 | ok better |
| B_causal_hyst0.1 | 0.8239 | 0.6384 | 0.7595 | 0.355* | 6.12* | 2.77 | 3.94 | 0.99 | 0.197/16.1/6.79 | 0.275*/3.2*/10.88 | 0.239/16.6/6.97 | 0.208/9.8*/7.66 | 0.614*/12.6/8.38 | 0.464*/11.0*/7.88 | ok better |
| B_causal_hyst0.15 | 0.8253 | 0.6402* | 0.7581 | 0.305* | 5.31* | 2.33 | 3.67 | 0.91 | 0.197/16.2/6.79 | 0.262*/2.9*/10.95 | 0.252/17.0/6.98 | 0.208/9.9*/7.68 | 0.608*/12.2*/8.37 | 0.454*/10.8*/7.91 | ok better |
| B_causal_hyst0.2 | 0.8254 | 0.6400* | 0.7592 | 0.270* | 4.88* | 2.05 | 3.51 | 0.90 | 0.185/16.6/6.79 | 0.242*/2.7*/11.06 | 0.252/17.1/7.01 | 0.195*/9.7*/7.71 | 0.581*/11.9*/8.45 | 0.447*/11.0*/7.98 | ok better |
| B_offline_hyst0.1 | 0.8286* | 0.6397* | 0.7669 | 0.294* | 5.14* | 2.24 | 3.74 | 0.99 | 0.185/15.6/6.76 | 0.282*/3.1*/10.79 | 0.201/16.2*/6.94 | 0.214/9.8*/7.67 | 0.611*/11.7*/8.41 | 0.414*/9.6*/7.83 | ok better |
| B_causal_nod4_hyst0.1 | 0.8225 | 0.6378 | 0.7568 | 0.335* | 5.64* | 2.44 | 3.91 | 0.90 | 0.153*/16.1/6.79 | 0.254*/2.9*/10.45 | 0.182*/16.8*/6.91 | 0.201*/9.7*/7.68 | 0.606*/11.9*/7.99 | 0.464*/10.2*/7.77 | ok better |
| B_causal_nod4_hyst0.15 | 0.8215 | 0.6382 | 0.7525 | 0.292* | 5.02* | 2.03 | 3.68 | 0.81 | 0.153*/16.1/6.78 | 0.234*/2.7*/10.44 | 0.195/16.5*/6.89 | 0.201*/9.8*/7.69 | 0.586*/11.6*/7.90 | 0.454*/10.3*/7.79 | ok better |
| **B_causal_nod4_hyst0.2 (CHOSEN)** | 0.8233 | 0.6373 | 0.7602 | 0.265* | 4.72* | 1.98 | 3.52 | 0.90 | 0.153*/16.1/6.77 | 0.204*/2.4*/10.49 | 0.208/16.7/6.91 | 0.189*/9.8*/7.70 | 0.556*/11.1*/7.96 | 0.452*/10.3*/7.82 | ok better |
| B_causal_nod4_hyst0.3 | 0.8234 | 0.6354 | 0.7661 | 0.250* | 4.80* | 2.05 | 3.38 | 1.18 | 0.166*/16.3/6.77 | 0.200*/2.3*/10.48 | 0.208/17.0/6.91 | 0.189*/9.8*/7.69 | 0.513*/10.7*/7.79 | 0.412*/10.0*/7.82 | ok better |
| EMA_th0.31 (non-learned ablation) | 0.8203 | 0.6377* | 0.7505 | 0.362* | 6.13* | 2.39 | 4.22 | 0.92 | 0.159/16.1/6.69 | 0.359*/4.0*/10.51 | 0.277/18.3/6.81 | 0.264/11.0/7.57 | 0.618*/13.0*/8.07 | 0.539*/11.6*/7.65 | ok better |
| EMA_th0.31_hyst0.1 (non-learned) | 0.8242* | 0.6334 | 0.7755 | 0.239* | 5.08* | 2.03 | 3.62 | **1.53\*** | 0.134*/16.8/6.74 | 0.247*/2.9*/11.12 | 0.302/18.3/6.96 | 0.176*/11.1/7.72 | 0.486*/11.0*/8.68 | 0.479*/11.8*/8.07 | ok better |
| EMA_th0.31_hyst0.2 (non-learned) | 0.8217 | 0.6307* | 0.7802 | 0.225* | 5.22* | 1.97 | 3.61 | **1.73\*** | 0.146/16.9/6.75 | 0.220*/2.4*/11.47 | 0.302/18.2/7.08 | 0.164*/11.0/7.77 | 0.479*/10.8*/8.89 | 0.472*/12.3/8.35 | LOSS(F1@4) better |

### Failures and caveats in the log
- **Route A fails the guardrail.** All Route A configs that use the spec's theta rule are `LOSS(F1@4)`, because of the score shift above. Raising theta to 0.65 or 0.72 fixes it and gives very good stability, but that theta was picked on the val pseudo-video itself, so I did not select it.
- **hyst 0.3** pushes F1@4 below H9's point estimate, and dup-blink rises to 1.18. That is where the delta sweep stops.
- **First-frame cost.** At frame 0 of each run, with no history, the chosen model's F1@8 is 0.810 against H9's 0.819. That is the start-up cost of the temporal features, paid after every detection gap. F1@4 at frame 0 is 0.638 against 0.638.
- **Machine load.** The first batch of evaluations was killed and rerun after I found HGB predict_proba being called once per frame with 64 OpenMP threads on a machine at load ~250. I batched it; the outputs are unchanged.

## Chosen configuration and evaluation

**Chosen: `models/B_causal_nod4_hyst0.2.pkl`.**
- **Features and route:** causal feature set sf + tc (no D4), Route B cross-fitting.
- **Thresholds:** theta = 0.55 for the clip model (fold models 0.56 / 0.58), hysteresis delta 0.2, so a candidate stays kept down to p >= 0.35 while it is linked to an arm kept at t−1.
- **Online:** yes. It uses only frames ≤ t.
- **Why this one:** among configs with accuracy within noise of H9 or better (both F1 point estimates ≥ H9, no `LOSS`), it has the largest stability gain. It also does not need a D4 pass. B_causal_hyst0.2, which adds D4 features, has slightly higher F1 (0.8254 / 0.6400, with the F1@4 CI excluding 0) but is less stable on sleepy_t04A, flip_i2 and sleepy_t04B, and costs a second network. B_offline_hyst0.1 is the most accurate (0.8286* / 0.6397*) but it is offline and less stable.

**Harness run (authoritative):**
```
cd .../temporal/harness && PY run_postproc.py --module ../cand_learned_rescorer/cand.py --name cand_learned_rescorer --base h9 --internals --nproc 8 --kwargs '{"model": "models/B_causal_nod4_hyst0.2.pkl"}'
```
- Output: `harness/results/cand_learned_rescorer/`, copied to `results/FINAL_cand_learned_rescorer/`.
- Summary line: `ACCURACY ok STABILITY better (11 sig better / 0 sig worse of 14 vs h9)`.

### Pseudo-video vs raw H9 (paired bootstrap by split_group_id, 95% CI)

| metric | rescorer | H9 | diff [CI] |
|---|---|---|---|
| F1@8 | 0.8233 | 0.8210 | +0.0023 [−0.0029, +0.0075] |
| F1@4 | 0.6373 | 0.6359 | +0.0013 [−0.0028, +0.0061] |
| recall@8 | 0.7602 | 0.7543 | +0.0060 [−0.0012, +0.0131] |
| precision@8 | 0.8979 | 0.9007 | −0.0029 [−0.0123, +0.0069] |
| \|dn\| | 0.265 | 0.530 | −0.265 [−0.315, −0.219] * |
| events/100 | 4.72 | 9.01 | −4.28 [−5.65, −3.28] * |
| split / merge per 100 | 1.04 / 0.93 | 1.72 / 1.76 | −0.68 * / −0.83 * |
| det-flicker/100 | 3.52 | 5.84 | −2.32 [−3.06, −1.72] * |
| dup-blink/100 | 0.89 | 0.94 | −0.05 [−0.25, +0.14] |
| tip-error jitter | 1.72 px | 1.67 px | +0.05 [+0.003, +0.10] * (small worsening) |

By regime:
- **Rest:** F1@8 +0.003 and F1@4 +0.002 (both not significant); \|dn\| 0.234 vs 0.482 *; events 4.0 vs 7.7 *.
- **Move:** F1@8 +0.002 and F1@4 +0.000 (not significant); \|dn\| 0.298 vs 0.582 *; events 5.5 vs 10.4 *.

Other pseudo metrics:
- Mean linker track length 20.8 vs 13.7.
- idsw_linker 0.67 vs 0.77 per 100.
- FP per frame 0.87 vs 0.83.

### Real clips vs raw H9 (paired block bootstrap, 20- or 30-transition blocks)

| clip | \|dn\| diff [CI] | events/100 diff [CI] | mean arms (H9) | tracks (H9) |
|---|---|---|---|---|
| flip_i2 | 0.153 vs 0.223, −0.070 [−0.136, −0.019] * | 16.1 vs 15.9, +0.22 [−1.26, +1.73] | 6.77 (6.70) | 73 (74) |
| sleepy_t04A | 0.204 vs 0.553, −0.349 [−0.421, −0.259] * | 2.37 vs 6.47, −4.09 [−4.93, −3.10] * | 10.49 (10.54) | 77 (211) |
| flip_i3_R1W1 | 0.208 vs 0.270, −0.063 [−0.178, +0.038] | 16.7 vs 18.5, −1.87 [−4.43, +0.21] | 6.91 (6.79) | 54 (67) |
| flip_i9_R3W1 | 0.189 vs 0.327, −0.138 [−0.262, −0.038] * | 9.80 vs 11.34, −1.55 [−2.93, −0.57] * | 7.70 (7.59) | 46 (58) |
| sleepy_t04B | 0.559 vs 0.720, −0.160 [−0.246, −0.073] * | 11.1 vs 14.2, −3.09 [−4.47, −1.72] * | 7.96 (7.94) | 199 (289) |
| sleepy_t06C | 0.452 vs 0.653, −0.201 [−0.313, −0.121] * | 10.3 vs 13.7, −3.36 [−5.25, −1.85] * | 7.82 (7.66) | 177 (250) |

- **sleepy_t04A by event kind:** split, merge, appear and vanish all roughly halve or better, each with a CI that excludes 0. Appear+vanish go from 2.2 to 0.37 per 100, so the blinking near-threshold arm is gone. Split+merge go from 3.8 to 1.8.
- **flip_i2:** split and merge rise slightly, from 0.1 to 0.28 and 0.19 per 100 (CI lower edge at 0). Jumps are unchanged, at 11.4 vs 11.8. As the harness notes, articulation jumps are not a score problem.
- **Tip residual** (source px) does not change on any clip; every CI covers 0.
- **Arm counts** are not reduced on any clip.

### Real val single-frame check (478 crops, paper scorer `harness/score.py` at 8 px; F1@4 with the same matcher)

The chosen model is temporal, so its single-frame-features counterparts are scored here:

| model | val F1@8 | R@8 | P@8 | val F1@4 |
|---|---|---|---|---|
| raw H9 | 0.8217 | 0.7557 | 0.9002 | 0.6375 |
| A_sf (train-crop route) | 0.8279 | 0.7950 | 0.8636 | 0.6255 |
| A_sf_d4 | 0.8318 | 0.7925 | 0.8751 | 0.6285 |
| B_sf (group-clean*) | 0.8223 | 0.7590 | 0.8971 | 0.6341 |
| B_sf_d4 (group-clean*) | 0.8271 | 0.7648 | 0.9004 | 0.6372 |

\* "Group-clean" means each crop is scored by a model that never saw its split_group_id: a fold model for the 348 crops whose group is in the cross-fit, and the all-val-pseudo model for the rest.

- Real-val gains and losses have the same sign and size as on the pseudo-video. For example, A_sf scores 0.8252 / 0.6236 on pseudo and 0.8279 / 0.6255 on real val. So the rescorer is not winning on pseudo-specific artefacts.
- The single-frame F1@8 gain the spec expected (+0.005–0.015) appears only with D4 features (+0.005 to +0.010). With Route A it comes at an F1@4 cost.
- No network was trained, so there are no other val numbers to report.

### Calibration and importances
- **Chosen model, OOF reliability on val pseudo** (p bin → fraction positive): 0.1–0.2 → 0.17, 0.3–0.4 → 0.33, 0.5–0.6 → 0.60, 0.7–0.8 → 0.74, 0.9–1.0 → 0.98. It is well calibrated.
- **Route A on val:** over-confident. 0.5–0.6 → 0.40, 0.8–0.9 → 0.62. The full curves are in `models/*.json`.
- **Per-candidate AUC on val pseudo:** the chosen model 0.919, raw H9 score 0.921, D4 variants 0.924.
- **Permutation importance** (AUC drop on training rows): causal EMA score 0.134, arc length 0.013, score 0.008, mean linked score over the last 5 frames 0.007, seed logit hv 0.004, nearest-higher distance 0.003, then base distance to the centre. Map features and n_kept are each under 0.002.

So the model is not a better per-frame classifier than H9's score. It wins by smoothing the score over linked candidates and pairing that with hysteresis. Against the hand-set EMA+hysteresis rule, learning adds three things:
1. It does not inflate duplicates. Dup-blink is 0.89 vs 1.53* and 1.73*; the arc-length and nearest-higher features suppress partial copies.
2. It keeps F1@4. The rule is `LOSS(F1@4)` at delta 0.2.
3. It is more stable on flip_i3 and sleepy_t06C.

The hand-set rule matches it on pseudo \|dn\|.

## Cost
- **GPU:** H9 + D4 inference on the 3200 Route A training frames took 118 s + 86 s on cuda:0, with peak 1.9 GB. Nothing else used a GPU, and no network was trained.
- **Training:** CPU only. Each model takes 3–30 min wall on a machine shared at load 150–280, most of it in the theta search over 84 values with NMS and hysteresis decoding. The fitting itself takes seconds.
- **Added latency per frame:** 70 ms (flip_i2) and 110 ms (sleepy_t04A) on one CPU core under heavy shared load (`timing.py`). This is unoptimised numpy: dense Chamfer for 5 look-back links plus ICP per frame. The GBDT and decoding are under 1 ms. The online chosen config needs no extra network pass. D4 variants would add a D4 forward pass, roughly 27 ms/frame eager in my cache run.
- **Memory:** negligible. The model pickle is about 0.5 MB.

## Visual (internal only; approved clips only)
These are side-by-side views, raw H9 (orange) and rescorer (cyan), of the 30-s window with the most H9 events plus \|dn\|:
- **sleepy_t04A**, t = 109–139 s: 65 H9 events → 19. Files: `viz/sleepy_t04A_worst30s.mp4`, `viz/sleepy_t04A_contact.jpg`.
- **flip_i2**, t = 388.5–418.5 s: 98 → 86. Files: `viz/flip_i2_worst30s.mp4`, `viz/flip_i2_contact.jpg`.

## Deviations from the spec
1. **Folder:** I used `cand_learned_rescorer/` as the task instructed, not `temporal/rescorer/`.
2. **No `LINK`, `ens_vote` or `byte_hyst` modules exist**, so I implemented my own linker (above), my own D4 "z" (logit margin over D4's tau 0.24) and my own causal hysteresis.
3. **theta is chosen on out-of-fold p** (a grouped 3-fold within the training data) instead of in-sample p, so in-sample over-fitting cannot set it. The selection rule itself is the spec's.
4. **Early stopping** is a manual grouped holdout with warm-start log-loss checks, because sklearn's built-in early stopping is not grouped.
5. **`s2` is unavailable**, because H9 uses o2o scoring.
6. **The real-val single-frame check of Route B** uses a group-clean fold readout (explained above).
7. **The final config adds hysteresis (delta 0.2) on p**, the spec's optional byte_hyst step. The plain-threshold models are in the log.

## Harness notes
- I found no harness bugs.
- `run_postproc.py` per-unit timing includes each worker's one-off cache loads. My cand.py also loaded D4 inside that run, now skipped for no-D4 models. So `run.json` pseudo_s (3441 s) is not a per-frame latency; use `timing.py`.
- The cached `nms_m` is fp16. Re-applying NMS on CPU differs from GPU NMS on 2 of 5120 pseudo frames because of boundary rounding and ties.
- `harness/results/cand_learned_rescorer/` is the only thing I wrote outside this folder, through the sanctioned `run_postproc.py`. A temporary parity run there was deleted.
- `results/` holds about 2.4 GB of prediction JSONs, one set per config. They can be deleted except `FINAL_*`.
