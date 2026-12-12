# Late fusion of our tracer and YOLO26s-pose (2026-11-20)

Val (478 crops, 4,801 GT arms) was used only for selection. Every fitted model was fitted on train1000 only. No
test or test_locked file was opened. Network weights, CORE/, SCRIPTS/, stage1/ and methods/ are unchanged; this
folder only reads them. GPU: inference only on CUDA_VISIBLE_DEVICES=1 (YOLO, about 2 GB); CPU: taskset 40-51.

## Setup

- YOLO env: `setup_env_local.sh` is `methods/yolo_pose/final/setup_env.sh` with only VENV and HERE changed, and
  it builds `yolo_venv/`. The host driver is 580.178.04, so the pinned torch 2.15.0+cu132 runs (RTX A6000) and
  no substitute build was needed. Val check: `harness/run_predictor.py` with `config_base_local.json` (only the
  weights path is absolute) gives TP 3604 / FP 613 / FN 1197, F1 0.7993. Every polyline is identical to
  `val_preds_base.json` (max coordinate difference 0.0).
- `yolo_dump.py`: YOLO base, single view with pad 64, network conf 0.05 instead of 0.4. It records score, 12
  keypoints, keypoint conf, box and `base_keep`, the frozen post-processing applied to these candidates. The
  base-kept subset reproduces F1 0.7993 / 0.5964 exactly. Candidates: val 9,663 (4,217 base-kept); train1000
  20,153.
- Our candidates: the stage-1 WIDE dumps (`stage1/dumps/{val,train1000}_wide.pkl`, stock published tracer,
  every tip peak >= 0.1, before rescoring): val 6,842, train1000 14,627.
- `build.py`: per candidate, the stage-1 fast features (tracer scalars, Hydra maps sampled along the polyline,
  within-source context). For YOLO, the polylines are resampled to the tracer's 4 px vertex spacing for sampling
  only; the identity is the mean Hydra embedding along the arm, and tracer-only scalars are NaN. It also stores
  the stage-1 rescorer score and the scorer cost matrix vs GT.
- `fl.py`: pooled features. They are the 38 stage-1 columns, plus source, YOLO conf / relative conf / rank /
  base_keep / keypoint-conf mean, min, base and tip, plus cross-source agreement: Chamfer to the nearest
  candidate of the other source, its overlap both ways, its own confidence, the Chamfer to the nearest strong
  candidate of the other source, the count within 8 px, length ratio and identity distance. On train1000 the
  stage-1 score `s1` is out of fold: the stage-1 arm models were refit with the same recipe in grouped 5-fold,
  because the shipped models were fitted on train1000 and are in-sample there. Labels follow the stage-1
  recipe: non-unique arm labels at 8 px and 4 px, with the score as the mean of two HGB classifiers. A pair is a
  duplicate when both members are within 12 px of the same nearest GT. Selection is greedy NMS in score order
  with the learned pair model.

## Experiments (val; P/R/F1 at 8 px and 4 px)

| # | idea | P@8 | R@8 | F1@8 | P@4 | R@4 | F1@4 | decision |
|---|---|---|---|---|---|---|---|---|
| E0a | stage-1 replay (WIDE + rescore, no EndFix) | 0.8746 | 0.7696 | 0.8187 | 0.6459 | 0.5684 | 0.6047 | reference (= stage1 S1) |
| E0b | YOLO base (base_keep subset) | 0.8546 | 0.7507 | 0.7993 | 0.6377 | 0.5601 | 0.5964 | reference (exact) |
| E0c | union recall of the two final outputs (stage-1 E2E + YOLO) | | 0.8361 | | | 0.6622 | | 0.836 reproduced |
| E0d | oracle recall of the candidate pools: ours / YOLO / pooled | | 0.854 / 0.885 / **0.940** | | | 0.612 / 0.644 / 0.739 | | ceiling of any selection |
| E0e | naive union: stage-1 output + YOLO arms >= d px from it (d 6/8/10/12) | 0.829 | 0.804 | 0.8163 (d10) | 0.601 | 0.583 | 0.5919 | reject: below stage 1 at every d |
| E1 | ours-only refit in this machinery (sanity) | 0.8701 | 0.7740 | 0.8192 | 0.6399 | 0.5693 | 0.6025 | = stage 1 |
| E2 | pooled, own-source features only | 0.8608 | 0.7842 | 0.8207 | 0.6340 | 0.5776 | 0.6045 | +0.002 |
| E3 | + cross-source agreement features | 0.8602 | 0.7846 | 0.8207 | 0.6314 | 0.5759 | 0.6024 | no gain |
| E4 | + out-of-fold stage-1 score (thr 0.575, dup 0.3) | 0.8671 | 0.7817 | 0.8222 | 0.6354 | 0.5728 | 0.6025 | keep model |
| E5 | E4 with per-source thresholds (ours 0.80, YOLO 0.45, dup 0.3) | 0.8864 | 0.7688 | 0.8234 | 0.6575 | 0.5703 | 0.6108 | keep (fixes the source calibration, D2) |
| E6 | same-arm geometry at E4/E5: keep ours / keep YOLO / arc-length average (frac) / snap ours' vertices halfway to YOLO (snap) | see final.log | | | | | | YOLO geometry -0.013 @8; averaging +0.023 @4 |
| F | **E5 + snap merge + EndFix (ours' tracer scalars)** | **0.8883** | **0.7705** | **0.8252** | **0.6828** | **0.5922** | **0.6342** | **final** |

E6/F detail (`final.log`, operating point ours 0.80 / YOLO 0.45 / dup 0.3): score|none 0.8234/0.6108, +EndFix
0.8243/0.6151. Ours geometry: 0.8223/0.6079, +EndFix 0.8232/0.6104. YOLO geometry: 0.8103/0.6046. frac:
0.8216/0.6329, +EndFix 0.8243/0.6338. snap: 0.8243/0.6287, **+EndFix 0.8252/0.6342**. EndFix on YOLO-only arms
(no tracer scalars) touches only 2 arms and changes nothing. The single-threshold point (0.575) with frac + EndFix
gives 0.8235/0.6283. About 80 configurations were compared on val, so the chosen point is optimistic by roughly
0.002.

## Final (val, `val_preds_fused.json`, `report_val.json`; harness matcher and hc.score agree)

| tol | stage 1 E2E P/R/F1 | YOLO base P/R/F1 | fused P/R/F1 | fused - stage 1 [95% CI] | fused - YOLO [95% CI] |
|---|---|---|---|---|---|
| 2 | 0.273/0.240/0.2551 | 0.269/0.236/0.2517 | 0.296/0.257/**0.2753** | +0.0202 [+0.0087, +0.0311] | +0.0236 [+0.0132, +0.0331] |
| 3 | 0.501/0.441/0.4690 | 0.497/0.437/0.4648 | 0.523/0.454/**0.4859** | +0.0169 [+0.0084, +0.0255] | +0.0210 [+0.0041, +0.0358] |
| 4 | 0.650/0.571/0.6080 | 0.638/0.560/0.5964 | 0.683/0.592/**0.6342** | +0.0262 [+0.0186, +0.0354] | +0.0379 [+0.0234, +0.0513] |
| 5 | 0.744/0.655/0.6967 | 0.720/0.633/0.6738 | 0.765/0.663/**0.7105** | +0.0139 [+0.0065, +0.0215] | +0.0368 [+0.0245, +0.0482] |
| 6 | 0.803/0.706/0.7512 | 0.782/0.687/0.7316 | 0.823/0.714/**0.7643** | +0.0131 [+0.0070, +0.0205] | +0.0327 [+0.0203, +0.0451] |
| 8 | 0.876/0.771/0.8201 | 0.855/0.751/0.7993 | 0.888/0.771/**0.8252** | +0.0051 [-0.0001, +0.0107], P(<=0) 0.028 | +0.0259 [+0.0149, +0.0367] |

Paired group bootstrap: 180 split groups, 2,000 draws, seed 20261120.

Union recall realised (8 px): union 0.8361, stage 1 0.7707, YOLO 0.7507, fused 0.7705. None of the extra
+0.065 is realised (-0.3%). At the E4 single-threshold point, R@8 is 0.7825 (18% realised) at lower precision.
At 4 px: union 0.6622, fused 0.5922, 23% of the extra over stage 1 realised. By GT category at 8 px: both 3,290
(fused finds 3,247), stage-1-only 410 (345), YOLO-only 314 (74), neither 787 (33).
Why the YOLO-only arms are lost (`diag_yonly.py`): of the 314, 174 score below threshold (median fused score
0.42); 98 are suppressed as duplicates of a kept arm, 88 of them by one of ours that is a near-miss (median
6.9 px to its nearest GT); 42 are kept and matched.

## Diagnostics

- D1, train->val shift: the train1000 crops are training images of both networks. The fraction of candidates
  within 8 px of a GT is 0.938 (ours) / 0.667 (YOLO) on train1000, against 0.754 / 0.585 on val. For confident
  candidates, ours with s1 >= 0.65 gives 0.987 vs 0.868 and YOLO base-kept gives 0.911 vs 0.864. Our network
  is the more overfit of the two.
- D2, calibration of the fused score on val (bin -> TP rate): ours 0.5-0.6 -> 0.49 and 0.7-0.8 -> 0.63; YOLO
  0.5-0.6 -> 0.71 and 0.7-0.8 -> 0.76. On train1000 both are near 0.8-0.97. The fused model over-trusts ours on
  val, which is why per-source thresholds (E5) help.
- D3, grouped 5-fold CV on val (DIAGNOSTIC ONLY: fitted on val folds, never selectable): best 0.8252 / 0.6130
  at thr 0.325 (`exp3.log`), against 0.8234 / 0.6108 for the train1000 fit with per-source thresholds. Removing
  the shift is worth about 0.002, so the features limit the selection, not the shift. This matches the rescore
  lens.
- Orientation: 99.7% of cross-source duplicate pairs agree base-to-base, so the merges need no flip.

## Cost

Single thread, CPU maps, batches of 8, on the loaded 64-core box (stage-2 training running), 240 val crops:
the stage-1 post (rescore + EndFix) takes 14.1 ms/crop and the fusion post (YOLO-candidate features + pooled
tables + 3 HGB + NMS + snap + EndFix) takes 28.7 ms/crop, +14.6 ms. The deploy path (`build_lib.fuse_batch`)
reproduces `val_preds_fused.json` on 240/240 crops. Two networks: 1/57 s (ours, with the optimised stage-1 post)
+ 1/76 s (YOLO base) = 30.7 ms, 32.6 crops/s, plus 14.6 ms of fusion post = 45.3 ms, **22 crops/s**. That is 2.6x
slower than stage 1 (57 crops/s) and 3.4x slower than YOLO (76 crops/s). The fusion post is unoptimised Python
(the stage-1 post went from 15 ms to 5 ms after optimisation). Optimised, it would be about 25-28 crops/s.

## Files

`setup_env_local.sh`, `yolo_dump.py`, `build.py`, `fl.py`, `exp1.py` (E0-E4), `exp2.py` (D1, D2, E5, E6, D3),
`exp3.py` (D3b), `final.py` (EndFix and merge variants), `report.py` (final table, union accounting, bootstrap,
timing), `build_lib.py` (deploy path), `diag_yonly.py`. Results: `results.jsonl`, `exp1.json`, `exp2.json`,
`final.log`, `report_val.json`, `val_preds_fused.json`. Large tables: `tab_*.pkl`, `yolo_*.pkl`,
`exp1_models.pkl`, `final_*.pkl`.
