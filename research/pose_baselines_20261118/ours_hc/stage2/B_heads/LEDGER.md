# B_heads ledger: learned end-point and arm-quality heads on the GRU tracer

Direction: move stage-1's post-hoc parts (EndFix HistGB, rescore HistGB) into the tracer as learned heads
on its GRU state + local patch; compare (a) heads instead of the HistGB parts, (b) heads as extra features.
GPU0 (shared with another direction), CPU via taskset (52-62 / 12-21,25,27). Val only for scoring/selection;
everything fitted on TRAIN crops (train1000 or refreshed generations of all 4,062 train crops). No test file.

Reference (stage-1 chain, published tracer, `runs/published_refit` models): val F1@8 **0.8203** (P 0.8762 R 0.7711),
F1@4 **0.6091**, F1@2 0.2546. `evalh.py --variants base` reproduces it exactly from the collected candidates.

## Round 1 (2026-11-20, 17:47-21:20 PST)

### Failure analysis of the stage-1 chain on val (`analysis/fail.py`, output `analysis/fail_published_refit.txt`)
- 4,225 predictions, 4,801 GT, 3,702 matched at 8 px; only 74% of those are within 4 px.
- End errors of 8-px matches: **base median 6.4 px (p90 16.2, 39% > 8 px)**, tip median 3.0 px (p90 13.3, 17% > 8 px).
  In the (4, 8] px band the base is the worse end in 65% of arms (median 10.1 vs 5.2 px).
- Oracle end snap (replace a matched arm's end by the GT end): base only F1@8 0.8316 / F1@4 **0.6523**;
  tip only 0.8351 / 0.6475; both 0.8440 / **0.6936**. End geometry is the main 4-px lever.
- Selection: GT covered by some WIDE candidate at 8 px 86.3% (4 px 61.3%); oracle selection 0.921 / 0.660.
- Chain FP@8: 43 duplicates, 394 near misses (8-20 px), 86 far. FN@8: 716 have a prediction within 20 px,
  146 had a WIDE candidate within 8 px (selection miss), 237 had none (seed/trace miss).

### Method (round 1)
The published tracer's rollout is kept frozen (setup showed that any trunk fine-tune costs ~-0.003 on the chain);
new heads read its per-walker GRU states, recorded by an instrumented copy of the rollout (`itrace.py`;
arms identical to eval_tracer's WIDE candidates, checked). `collect.py` stores per WIDE candidate: h_first (tip),
h_last (stop/base), h_mean, state-prob stats, 21-ch local-frame patches (18 Hydra logits + RGB, 24x24 at 2 px) at
both ends, stage-1 features, EndFix grid samples and GT labels. `train_heads.py` trains EndHead(base), EndHead(tip)
and QualHead jointly (smooth-L1 on clipped end offsets for candidates within 10 px of a GT; BCE on <=8 / <=4 px
labels; optional 3rd output = "is the matcher's one-to-one match", i.e. true and non-duplicate). Training data:
refreshed generations of the TRAIN crops (g0031 from stage2/refresh_study and a private g0032 in `study/`,
published hydra.pt; hoped to be val-like, but see D1: they are as clean as train1000). `evalh.py` runs the chain
with parts swapped; it reproduces eval_tracer.py's stage-1 numbers exactly from the collected candidates (E0), and,
since the tracer trunk is frozen, eval_tracer.py's own output for this tracer is the stage-1 row.
"Fine-tune from the published tracer": round 1 trains the new heads with the trunk frozen (trunk lr 0). A joint
fine-tune was not run: the setup check showed trunk fine-tunes cost ~-0.003 on the chain, and the heads' training
signal is limited by the data (D1-D3), not by the trunk.

### Experiments
| # | heads run | train data | variant | F1@8 | F1@4 | F1@2 | vs stage 1 | decision |
|---|---|---|---|---|---|---|---|---|
| E0 | (none) | train1000 models of runs/published_refit | base (evalh reproduction) | 0.8203 | 0.6091 | 0.2546 | = | exact reproduction of stage 1 from collected candidates |
| E1 | H0_t1000 (hidden + patch, 12 ep) | train1000 (WIDE cands) | a_end / a_qual t0.65 / a_both t0.65 | 0.8190 / 0.8164 / 0.8151 | 0.6036 / 0.6064 / 0.6017 | | worse | heads on the same 1,000 crops as HistGB overfit (hold loss rises after ep 3) |
| E2 | H1x_g31 (hidden + patch, 12 ep) | g0031 minus train1000 crops (3,062) | a_end / a_qual t0.65 / b_score t0.65 / b_end | 0.8190 / 0.8181 / 0.8198 / 0.8203 | 0.6051 / 0.6058 / 0.6092 / 0.6082 | | noise | (b) stacking gives nothing; val AUC8 0.859 (stage-1 HistGB 0.858) |
| D1 | (diagnostic) | | domain stats of WIDE cands | | | | | **refreshed g0031 is as clean as train1000**: GT cover@8 98.1% vs val 86.3%, median cost 1.82 vs 3.2 px, base err 4.9 vs 8.8 px. Hydra memorised the train crops; flips/turns/colour do not break it |
| D2 | (diagnostic) | 256 train crops, degraded pixels before Hydra | cover@8 / base err | | | | | colour 0.978/5.0; blur3 0.972/5.4; blur6 0.917/7.2; down0.35 0.979/5.1 (memorisation survives); early Hydra checkpoints of the frozen run: ep010 0.885/9.3, ep020 0.917/9.0, ep040 0.945/8.3 (val-like magnitudes) |
| D3 | S1_*probe (stage-1 HistGB refit, 256 crops each) | final Hydra+colour / blur6 / ep020 / ep010 | base | 0.8153 / 0.8146 / 0.8113 / 0.8111 | 0.5997 / 0.6008 / 0.5950 / 0.5840 | 0.2438 / 0.2377 / 0.2382 / 0.2138 | | val-like noise from other checkpoints does NOT transfer (style mismatch; ep010 EndFix hurts F1@2 most); clean final-Hydra maps are the best training source |
| E3 | S1_g31 / S1_g3132 (stage-1 HistGB refit) | all 4,062 refreshed crops / both generations (8,124) | base (thr 0.65 dup 0.4) | 0.8189 / 0.8196 | 0.6064 / 0.6094 | 0.2492 / 0.2502 | noise | HistGB parts saturate: 4-8x more (clean) data does not help; grid best 0.8197 |
| E4 | H2_g3132_nohid_flip (patch-only heads, lateral-mirror aug, 4 ep, 104 s) | g0031+g0032 (8,124 crop draws, 118k cands) | a_end / a_endavg / **a_qual t0.65** / a_avg t0.65 / a_qual t0.7 | 0.8201 / 0.8194 / **0.8210** / 0.8206 / 0.8191 | 0.6074 / 0.6082 / **0.6101** / 0.6095 / 0.6127 | 0.2495 / 0.2537 / 0.2540 / 0.2535 / 0.2559 | +0.0007 / +0.0010 | **QualHead can replace both HistGB arm classifiers** (val AUC8 0.872 vs 0.858) at equal F1; the GRU hidden state hurts (E2 vs E4); EndHead ties EndFix at 8 px, -0.002 at 4 px |
| E5 | H3_g3132_nohid_flip_uniq (E4 + 3rd QualHead output: "is the paper matcher's one-to-one match at 8 px", i.e. true AND non-duplicate; 173 s) | g0031+g0032 | a_qual thr 0.55-0.7 with score = mean(p8,p4) / p_unique / mean of 3; a_avg (with HistGB score) | best 0.8222 (mean(p8,p4), t0.6) | 0.6072 (same point); best 4 px 0.6119 (t0.7, F1@8 0.8185) | | noise | unique head AUC 0.888 but as the selection score it loses recall (0.80-0.81 @8); all variants lie on the stage-1 P/R frontier (8 px up = 4 px down); selection is saturated, as stage 1 found |
| E6 | E2_g32 (`train_end2.py`: patch-only EndHead trained on PERTURBED ends, random shift up to +-16 px along / +-6 px lateral, 40x40 stored patches, 6 ep, 94 s) | g0032 (40-px-grid patches) | a_end (iteration 1) / a_endavg (mean with EndFix) | 0.8176 / 0.8199 | 0.6054 / 0.6082 | 0.2522 / 0.2537 | worse | on train hold-out it recovers GT ends from +-16 px shifts (smooth-L1 ~2.0), on val it moves the base error only 8.79 -> 8.48 px (EndFix 8.46); iterating (it2/it3) is worse (8.54/8.56). The val end errors are not locatable from local map/RGB evidence learned on memorised train maps |
| E7 | H4_g3132_hid_patch (E4 with the GRU hidden states h_first/h_last/h_mean, no mirror aug, 228 s) | g0031+g0032 | a_end / a_qual t0.65 / t0.7 | 0.8196 / 0.8204 / 0.8184 | 0.6067 / 0.6080 / 0.6101 | 0.2522 / 0.2539 / 0.2559 | noise | hidden state adds nothing over patch-only (val AUC8 0.868 vs 0.872) |
| E8 | H2s1_g3132_nohid_flip (E4, seed 1) | g0031+g0032 | a_end / a_qual t0.6 / **t0.65** / t0.7 | 0.8187 / 0.8200 / **0.8212** / 0.8194 | 0.6067 / 0.6074 / **0.6101** / 0.6120 | 0.2511 / 0.2528 / 0.2547 / 0.2562 | +0.0009 [-0.0026, +0.0042] @8, +0.0010 [-0.0031, +0.0050] @4 | E4's QualHead result reproduces across seeds (0.8210/0.6101 vs 0.8212/0.6101); inside noise |
| E9 | H2ens2 (mean logits of E4, E8, E5[:2]) | | a_qual / a_avg / a_endavg | best 0.8213 (a_avg t0.6, F1@4 0.6070); a_qual t0.65 0.8207/0.6102; a_qual t0.7 0.8187/**0.6124** (-0.0016 [-0.0053,+0.0016] @8, +0.0033 [-0.0005,+0.0069] @4) | | | noise | ensembling moves along the same frontier |
| T0 | (none; D_hydra's TTA8 maps, read only) | D_hydra/runs/pubtracer_tta8/models.pkl (stage-1 parts refit on TTA8 train1000) | base on `data/tta8_val.pkl` | 0.8232 | 0.6250 | 0.2717 | (D_hydra H1) | exact reproduction of D_hydra's TTA8 chain from my collection (6,149 WIDE cands); base for heads-on-TTA tests |
| T1 | H2_on_tta8 (E4 heads, trained on NON-TTA g0031+g0032 maps, applied to TTA8 val candidates; `predict_heads.py`) | | a_end / a_endavg / a_qual t0.6 / t0.65 / a_avgA t0.65 (score = mean(HistGB, QualHead), ends = mean(EndFix, EndHead)) | 0.8216 / 0.8236 / **0.8252** / 0.8226 / 0.8244 | 0.6253 / 0.6266 / **0.6276** / 0.6295 / **0.6306** | 0.2692 / 0.2730 / 0.2740 / 0.2762 / 0.2753 | vs T0: a_qual t0.6 +0.0020 [-0.0011,+0.0054] @8, +0.0026 [-0.0002,+0.0054] @4; a_avgA t0.65 +0.0012 [-0.0021,+0.0045] @8, **+0.0055 [+0.0018,+0.0093] @4** | on TTA maps the heads add a little on top of the TTA-refit HistGB parts (b-stacking b_score/b_end/b_both: 0.8235-0.8251 / 0.6231-0.6278, noise) |
| T2 | H2ens_on_tta8 (mean logits of E4, E8, E5 heads, non-TTA trained) | | a_qual t0.6 / t0.65 / a_avgA t0.6 / t0.65 | **0.8261** / 0.8241 / 0.8259 / 0.8247 | 0.6278 / **0.6300** / 0.6279 / 0.6296 | 0.2743 / 0.2764 / 0.2714 / 0.2739 | +0.003 @8 / +0.003-0.005 @4 vs T0 | best F1@8 of the round (on D_hydra's TTA8 maps) |
| T3 | H5_tta32_nohid_flip (E4 recipe on D_hydra's TTA8 refreshed generation g0032, 4,062 draws, 102 s) / H6_g3132tta32 (g0031 + g0032 + TTA8 g0032, 12k draws) | | on TTA8 val: a_qual t0.6 / a_avgA t0.65 | H5 0.8239 / 0.8235; H6 **0.8264** / 0.8241 | H5 0.6240 / 0.6281; H6 0.6252 / 0.6276 | | noise vs T1/T2 | TTA-style training maps do not beat more non-TTA data; data quantity matters more (H6 AUC8 0.882) |
| T4 | Hens4 (mean of E4, E8, E5[:2], H6 heads) on TTA8 val | | a_qual t0.55 / a_avgA t0.65 (default thr) | **0.8274** / 0.8254 | 0.6254 / **0.6295** | 0.2718 / 0.2743 | vs T0: +0.0042 [+0.0011,+0.0078] @8 (t0.55) / +0.0022 [-0.0006,+0.0052] @8 and **+0.0045 [+0.0009,+0.0079] @4** (t0.65) | the 8-px point uses a val-chosen threshold |
| T5 | Hens4 on D_hydra's multi-scale TTA (ms100_125) val; parts = D_hydra/runs/pubtracer_ms100_125/models.pkl (base reproduced: 0.8219 / 0.6303) | | a_qual t0.5 / **a_avgA t0.6** / a_avgA t0.5 | 0.8241 / **0.8237** / 0.8259 | 0.6333 / **0.6339** / 0.6304 | 0.2746 / 0.2773 / 0.2722 | vs ms125 chain: +0.0023 / +0.0019 [-0.0013,+0.0049] / +0.0040 [+0.0004,+0.0082] @8; +0.0030 / +0.0035 [-0.0006,+0.0073] / +0.0001 @4. vs stage 1: a_qual t0.5 +0.0038 [-0.0032,+0.0114] @8, +0.0242 [+0.0156,+0.0327] @4 | QualHead is mis-calibrated on multi-scale maps (needs thr 0.5-0.6 instead of 0.65): thresholds were chosen on val |

### Round-1 conclusions
1. On the published Hydra maps the heads do what the HistGB parts do and no more. (a) A patch-only QualHead
   replaces both arm classifiers at equal F1 (0.8210/0.6101 and 0.8212/0.6101 in two seeds; +0.001, CI spans 0);
   the EndHead ties EndFix at 8 px and is 0.002 lower at 4 px; (b) stacking head outputs into the HistGB parts adds
   nothing. The GRU hidden state does not help (E2 vs E4, E7); the local patch carries the information.
2. Why: the train crops' maps are memorised by Hydra (D1: refreshed generations are as clean as train1000; flips,
   turns, colour, blur and resampling do not break it, D2). Every learned part, HistGB or head, is fitted on errors
   that are 2x smaller than val's and of a different kind. HistGB saturates at ~1,000 crops (E3); a CNN head needs
   ~8k crop draws to tie. Val-like error magnitudes from early Hydra checkpoints do not transfer (D3, style
   mismatch), and teaching the end head to recover artificially perturbed ends does not transfer either (E6).
3. On D_hydra's test-time-augmented maps (read only) the heads add a little on top of the refit parts:
   +0.002 to +0.004 at 8 px and +0.003 to +0.005 at 4 px (T1-T5), with CIs at the edge of 0; part of it is the
   val-chosen threshold (the QualHead's calibration shifts with the map style). Best: Hens4 on ms100_125 maps,
   a_avgA thr 0.6: 0.8237 / **0.6339** (stage 1 0.8203 / 0.6091; ms100_125 chain 0.8219 / 0.6303).

### Next round (proposal)
- The only data source that lets heads (or any post-hoc part) learn val-like errors is out-of-fold maps: a
  cross-fitted Hydra (e.g. 2 folds of the train split, each Hydra trained on one half from DINOv3 and run on the
  other). The published schedule is ~22 h per full run, so it needs a dedicated GPU and coordination with D_hydra;
  a shorter schedule risks the style mismatch seen in D3.
- If integration goes ahead: a single QualHead (patch-only, trained on all refreshed draws of the chosen map style)
  as the arm score, averaged with the HistGB score, and EndHead averaged with EndFix; recheck the threshold on the
  final map style.

### Files
- code: `itrace.py` (instrumented rollout), `collect.py` (+ `augsrc.py` degraded on-the-fly Hydra source),
  `heads.py`, `train_heads.py`, `train_end2.py` (perturbed-end head), `predict_heads.py`, `fit_s1.py`, `evalh.py`,
  `analysis/fail.py`, `analysis/stats.py`; logs in `logs/`, rows in `results.jsonl`, runs in `runs/`.
- data (`data/`, ~60 GB, can be deleted): val / train1000 / g0031 / g0032 collections (+ `_g40` 40x40-patch
  versions, `tta8_*`, `ms125_val`, `probe/`); private generation `study/cache/generations/g0032` (28 GB).
- Nothing running at the end of round 1.
