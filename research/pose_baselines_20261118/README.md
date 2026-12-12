# Arm-tracing baselines and hill-climb, 2026-11-18 to 2026-11-26

This folder holds the code, write-ups and aggregate results of one research campaign on DeepStarNoodles arm
tracing. The campaign had four parts.

1. **Baselines.** Six existing methods were tuned for our task. They were compared with the published pipeline
   (Hydra dense fields + GRU tracer) on the locked test split.
2. **Hill-climb of our pipeline.** First, learned decoding on the published networks ("stage 1"). Then fused
   networks that trace all arms in one pass: E22, H9, and D4 (H9 distilled into E22's size).
3. **Temporal stability.** Ways to stop H9's arms from flickering between video frames.
4. **AI judge.** A test of whether an AI model can spot H9's wrong arms. It could not, at a useful rate.

The code is kept as it ran. It is not maintained. Much of it assumes the campaign's data layout, local GPUs and
RunPod pods (`/workspace/pb`, see `harness/BRIEF.md`). The maintained versions of H9, D4 and the online hysteresis
filter (byte_hyst) are in [`CORE/deepstarnoodles/fused_arms/`](../../CORE/deepstarnoodles/fused_arms/), documented in
[`docs/fused-arm-models.md`](../../docs/fused-arm-models.md). They reproduce the campaign's kept arms exactly on all
478 val crops, and byte_hyst's output on all 7,398 frames of the temporal study.

## Layout

| Path | Contents |
|---|---|
| `REPORT.md` | One-page summary of the baseline comparison (table below). |
| `harness/` | Campaign brief (`BRIEF.md`), data export, scorer (`score.py`), common predictor runner and speed benchmark (`run_predictor.py`), FLOP counter, our pipeline as predictors (`ours_*`), pod helper, baseline hill-climb workflow (`hillclimb_workflow.js`). |
| `methods/<key>/` | One folder per baseline: `yolo_pose`, `keypoint_rcnn`, `sleap`, `dlc`, `armseg`, `classical`. `LEDGER.md` lists every experiment in order. `results.jsonl` and `best.json` hold their metrics. `code/` (and `configs/`, where present) holds the training code. `final/` is the frozen base version (predictor, configs, setup, README, val and test metrics). `audit/` is an independent audit of it. |
| `bench/` | Speed benchmark. Protocol and results in `SUMMARY.md` and `NOTES_base.md`. Raw timings of the base versions (`pod_out_base/`), of other configurations (`pod_out/`), and later runs of E22, H9, D4 and YOLO26s-pose (`quiet_20261122/`, `final_20261126/`). |
| `complexity/` | Parameters and GFLOPs per crop of each base version. |
| `analysis/` | `VERIFIED.md`: independent check of the claims about the base comparison (code in `verifier/`). `geometric_fidelity/`, `shape_armset/`, `video_downstream/`: trace geometry, arm sets, and behaviour on two unlabelled clips. `sleap_history/`: the campaign's SLEAP against an earlier SLEAP study. |
| `viz/` | Paired bootstrap statistics (`stats.py`, `stats_val.json`, `stats_test*.json`) and the scripts that drew the figures and videos. |
| `ours_fast/` | The optimized package of the published pipeline (the "Ours" row): setup, val and test metrics, pod logs, multi-process throughput. |
| `ours_tta/` | Test-time augmentation sweep on val. It is multi-pass, so it is not part of the base comparison. |
| `ours_hc/` | Hill-climb of our pipeline. `hc.py` and `cache_fields.py` are shared helpers. `readout_workflow.js` ran the last tracks and the test readout. |
| `ours_hc/stage1/` | Stage 1: the published networks with learned decoding (wider tracing, learned arm rescoring and duplicate suppression, an end-point corrector). Frozen predictor and ledger. |
| `ours_hc/lenses/` | Focused studies behind stage 1: `bases`, `dedup`, `recall`, `rescore`, `shape`. |
| `ours_hc/fusion/` | `design/`: design of one network that replaces the GRU tracer. `late/`: late fusion of our tracer with YOLO26s-pose. |
| `ours_hc/stage2/` | Tracer fine-tunes, learned tracer heads, mutually aware walkers and Hydra fine-tunes (`A_regime`, `B_heads`, `C_mutual`, `D_hydra`, `integ`). The frozen result (`final/`) is a four-Hydra ensemble with test-time augmentation. It is not a base version and was not scored on test. |
| `ours_hc/fused/` | The fused arm network. `stage0`: an arm head on the frozen Hydra. `stage1`: end-to-end training with a YOLO26s trunk (E22). `stage2`: training recipes. `ssl`: DINOv3 ConvNeXt-B trunk (H9). `distill`: H9 distilled into the E22 architecture (D4). |
| `ours_hc/keypoints/` | Arm bases, tips and body landmarks scored as point detections (val). |
| `ours_hc/tiphead/` | A recall-oriented tip keypoint head for Hydra. |
| `ours_hc/basepilot/` | Geometric re-definition of the annotated arm bases in the training labels. |
| `ours_hc/checker/` | Independent re-check of the `distill`, `tiphead` and `basepilot` claims. |
| `ours_hc/readout/` | The frozen test readout (`run_readout.sh`) and the test metrics of stage 1, E22, H9 and D4 (`TEST_metrics_*.json`). |
| `ours_hc/temporal_baseline/` | Arm-count and shape stability of H9, D4, stage 1, the published pipeline and YOLO26s-pose on two unlabelled clips. |
| `ours_hc/temporal/` | The H9 temporal-stability study: `REPORT.md`, one folder per candidate (`cand_*`, each with `RESULT.md` and `VERIFY.md`), the verifier folders (`verify_*`), the shared harness and the diagnosis. |
| `ours_hc/aijudge/` | The AI-judge test: code and aggregate results. |

## Data and scoring

- **Data.** The DeepStarNoodles arm dataset, version `noodles_final_20261026` (`harness/export.py`). All crops are
  512 x 512. Train has 4,062 crops and val 478 (4,801 arms). Test has 553 crops in 211 acquisition groups, with
  5,685 arms. A crop has 3 to 28 annotated arms.
- **Rules** (`harness/BRIEF.md`). Train on train, select on val, never open the test labels. `harness/score.py`
  refuses the test split unless an unlock file exists. That file was created only for the frozen readouts.
  Predictions on test were made from label-free images.
- **Matching** (the paper's rule: `harness/score.py` calls `deepstarnoodles.evaluate_decode.match_arms`). A
  predicted arm and an annotated arm match when their symmetric mean nearest-neighbour Chamfer distance is at most
  8 px. Predictions are resampled every 2 px. Annotated arms are Chaikin-smoothed and resampled every 1 px. Pairs
  are taken closest first, one to one. Precision, recall and F1 are pooled over all arms. Many results are also
  given at 4 px, a stricter test of arm geometry.
- **Statistics** (`viz/stats.py`). Paired bootstrap over acquisition groups (`split_group_id`): 2,000 draws, the
  same draws for every method. Holm correction at 8 px.

## Baselines against the published pipeline (test)

Copied from `REPORT.md` (2026-11-19). "Ours" is the published Hydra + GRU tracer.

Base version = one trained model, one pass per crop (no test-time augmentation, ensembles or weight averaging).
Same 512-px crops, the paper's scorer (Chamfer <= 8 px, one-to-one), test split scored once (553 crops, 211 groups,
5,685 arms). Paired bootstrap over acquisition groups (2,000 draws), Holm over the six comparisons.
Speed: one idle RTX A5000, common protocol (harness/run_predictor.py --bench), two repeats.

| Method | Test P / R / F1 | Diff. vs ours [95% CI], Holm p | Params (M) | GFLOPs/crop | Crops/s b1 / best | GPU MiB | Train GPU-h (final / campaign) |
|---|---|---|---|---|---|---|---|
| Ours (optimized package; reference code same F1, 7.4 / 14.3 crops/s) | 0.821 / 0.797 / 0.809 | | 91.1 | 259 | 56.4 / 57.3 | 995 | ~32 (Hydra 23.6 + tracer 8.5) |
| Keypoint R-CNN (ResNeXt-101, K 16) | 0.848 / 0.787 / 0.817 | +0.008 [-0.003, +0.019], 0.32 | 122.2 | 929 | 21.9 / 27.7 | 4,213 | 10.7 / 52 |
| YOLO26s-pose (K 12) | 0.848 / 0.774 / 0.809 | +0.000 [-0.010, +0.012], 0.93 | 11.2 | 36 | 51.0 / 75.8 | 2,521 | 5.3 / 30 |
| DeepLabCut 3 DEKR-W32 (K 8) | 0.876 / 0.729 / 0.796 | -0.013 [-0.027, -0.000], 0.15 | 29.4 | 86 | 8.9 / 52.1 | 5,383 | 6.4 / 58 |
| SLEAP top-down, ConvNeXt-T (K 8) | 0.835 / 0.753 / 0.792 | -0.017 [-0.030, -0.003], 0.07 | 175.8 | 1,125 | 5.0 / 7.8 | 11,117 | 10.1 / 27 |
| Arm instance seg., YOLO26s-seg | 0.799 / 0.745 / 0.771 | -0.038 [-0.063, -0.017], <0.001 | 11.4 | 50 | 38.6 / 38.6 | 3,165 | 11.1 / 48 |
| Classical (gradient-boosted pixel cascade, CPU) | 0.656 / 0.440 / 0.526 | -0.282 [-0.326, -0.238], <0.001 | 0 (trees) | n/a | 0.15 / 0.32 (CPU) | - | 0 GPU |

Test F1 by subset (development / StarDome / StarTrack): ours 0.795 / 0.914 / 0.868; Keypoint R-CNN 0.801 / 0.924 / 0.893;
YOLO pose 0.795 / 0.914 / 0.870; DLC 0.783 / 0.865 / 0.871; SLEAP 0.777 / 0.910 / 0.844; armseg 0.754 / 0.887 / 0.852; classical 0.529 / 0.569 / 0.444.
F1 by arm count (3-7 / 8-12 / 13+): ours 0.649 / 0.785 / 0.900; Keypoint R-CNN 0.686 / 0.788 / 0.899; YOLO 0.684 / 0.779 / 0.887.

Baseline tuning: 39-134 experiments each on validation (hill-climbing agents), base versions audited independently (all clean).
Caveats: training GPU-hours were on different and shared GPUs (ours: A6000 + RTX 5090; baselines: shared A5000/A40), so they are indicative.

The Holm p values above cover six comparisons. `viz/stats_test.json` was re-run on 2026-11-26 with stage 1, E22,
H9 and D4 added, so its family has ten comparisons and its Holm p values are larger (for example Keypoint R-CNN
0.48, YOLO26s-pose 1.0). The point estimates and intervals are the same.

## Hill-climb of our pipeline (test)

Each candidate was chosen on val, frozen, and then scored once on test. Stage 1 and E22 were scored on 2026-11-22.
H9 and D4 were finished after that, and were scored on 2026-11-26. Their ledgers state that no test file was opened.

Test numbers: `viz/stats_test.json` (reference: the published pipeline) and `ours_hc/readout/TEST_metrics_*.json`.
Val numbers: the published pipeline and stage 1 from `ours_hc/stage1/LEDGER.md`; E22 from
`ours_hc/fused/stage1/LEDGER.md`; H9 and YOLO26s-pose from `ours_hc/fused/ssl/LEDGER.md`; D4 from
`ours_hc/fused/distill/LEDGER.md`. Sizes from `REPORT.md`, `ours_hc/fused/stage1/best/complexity_r2.json`,
`ours_hc/fused/ssl/LEDGER.md` and `ours_hc/fused/distill/best/complexity.json`.

| Model | What it is | Params (M) / GFLOPs | Val F1 @8 / @4 | Test P / R @8 | Test F1 @8 [95% CI] | Test F1 @4 | Diff. vs published @8 [95% CI] | Diff. @4 [95% CI] | Holm p @8 |
|---|---|---|---|---|---|---|---|---|---|
| Published | Hydra + GRU tracer | 91.1 / 259 | 0.8015 / 0.5853 | 0.8206 / 0.7974 | 0.8088 [0.7716, 0.8383] | 0.5988 | | | |
| Stage 1 | published networks + learned decoding | | 0.8201 / 0.6080 | 0.8678 / 0.7828 | 0.8231 [0.7868, 0.8521] | 0.6165 | +0.0143 [+0.0097, +0.0189] | +0.0177 [+0.0128, +0.0233] | 0.000 |
| E22 | fused network, YOLO26s trunk | 14.3 / 52.5 | 0.8024 / 0.6084 | 0.8581 / 0.7585 | 0.8052 [0.7685, 0.8356] | 0.6162 | -0.0036 [-0.0159, +0.0087] | +0.0174 [+0.0018, +0.0331] | 1.0 |
| H9 | fused network, DINOv3 ConvNeXt-B trunk initialised from Hydra, YOLO26s neck, 640-px input | 98.8 / 295 | 0.8218 / 0.6391 | 0.9001 / 0.7699 | 0.8299 [0.7944, 0.8589] | 0.6523 | +0.0211 [+0.0094, +0.0327] | +0.0535 [+0.0412, +0.0664] | 0.000 |
| D4 | E22 architecture distilled from H9 (its dense maps, anchor heatmap, curves and scores) | 14.3 / 52.5 | 0.8121 / 0.6209 | 0.8611 / 0.7828 | 0.8200 [0.7843, 0.8489] | 0.6371 | +0.0112 [+0.0003, +0.0226] | +0.0383 [+0.0231, +0.0538] | 0.225 |
| YOLO26s-pose | best fast baseline, for reference | 11.2 / 36 | 0.7993 / 0.5964 | 0.8479 / 0.7738 | 0.8092 [0.7735, 0.8386] | 0.6140 | +0.0004 [-0.0103, +0.0123] | +0.0152 [-0.0003, +0.0313] | 1.0 |

- A Holm p of 0.000 means that none of the 2,000 bootstrap draws crossed zero.
- H9 has the highest test F1 of all models scored. Against stage 1 its gain is clear at 4 px,
  +0.0358 [+0.0243, +0.0470], but not at 8 px, +0.0068 [-0.0031, +0.0168], Holm p 0.498
  (`viz/stats_test_ref_stage1.json`).
- Against YOLO26s-pose (`viz/stats_test_ref_yolo_pose.json`), at 8 px and 4 px:
  - H9: +0.0207 [+0.0119, +0.0295] and +0.0383 [+0.0243, +0.0516], Holm p 0.000;
  - D4: +0.0108 [+0.0025, +0.0192] and +0.0231 [+0.0105, +0.0352], Holm p 0.044;
  - stage 1: +0.0139 [+0.0039, +0.0236] and +0.0025 [-0.0129, +0.0176], Holm p 0.04.
- H9 test F1 by arm count (3-7 / 8-12 / 13+) is 0.7105 / 0.7966 / 0.9063 (`TEST_metrics_h9.json`).
- Median Chamfer distance of matched test arms: stage 1 2.678 px, E22 2.634 px, D4 2.588 px, H9 2.528 px.

Speed (`bench/final_20261126/`, 2026-11-26). One RTX A6000 in a shared lab machine; another job ran on the
machine's other GPU (`nvsmi.csv`). 478 val crops, two repeats. These numbers are not comparable with the A5000
numbers in the baseline table.

| Model | Crops/s, batch 1 (p50 ms) | Crops/s, batch 8 | Crops/s, batch 32 |
|---|---|---|---|
| H9 | 57.98 / 57.63 (17.22 / 17.33) | 77.82 / 77.68 | 84.41 / 84.26 |
| D4 | 132.38 / 134.81 (7.45 / 7.39) | 184.87 / 187.45 | 218.08 / 218.99 |
| YOLO26s-pose | 53.42 / 56.93 (16.30 / 15.36) | 75.36 / 77.10 | 75.03 / 78.95 |

## Temporal stability of H9

From `ours_hc/temporal/REPORT.md` (2026-11-26). H9's arm count and arm shapes flicker from frame to frame. Seven
candidate fixes were built on top of H9, and a separate verifier checked each one. They were measured on a
pseudo-video built from labelled val crops and on unlabelled clips of resting and righting animals. Test data was
not used.

**Main finding.** Most of the flicker is bookkeeping, not vision. The fixes that work decide over time whether an
arm exists, and they need no retraining. The report first recommended a combination: byte_hyst (score hysteresis
per arm) followed by an RTS smoother with raw ICP alignment. Against raw H9 it halved arm-count flicker |dn|
(pseudo-video 0.530 to 0.275, resting star 0.553 to 0.304, righting juvenile 0.223 to 0.146). It cut tip jitter
on the pseudo-video from 1.67 to 1.32 px. Pseudo-video F1 stayed level (F1@8 0.823 vs 0.821, F1@4 0.636 vs
0.636). tube_hmm was the most stable at rest (|dn| 0.092), but it deletes real arms during fast righting.

**Not fixed by any method.** During righting, some arms get no H9 proposal at all in some frames (68% of the count
flicker on the flip clip). On long arms, H9 often traces a near-parallel second copy that blinks on and off.

**Addendum: independent check (workflow wf_20885a7f-de4).** The results reproduce: predictions match byte for
byte, and all 1,290 harness numbers match. Several claims were corrected:

- The flip-clip gains are trends, not significant. An exact paired sign-flip test gives p 0.06-0.70, and the
  stability votes fall from 13/0 to 8/0 of 14. Pseudo-video and the resting clips stay significant.
- The smoother moves arms more than first stated. 6.3% of clip arms move more than 4 px; the worst move is
  21.7 px. The moves tend to go off the arm. On moving pseudo-video the smoother slightly worsens tip error.
- byte_hyst accepts real new arms late on resting footage (on sleepy_t04A, 30 of 48 onsets at least one frame late).
- The two cheap fixes for these costs did not work.

**Revised recommendation.** Use byte_hyst (online) to stabilise arm counts on resting and moving footage, with the
caveat about late acceptance at rest. Use the RTS smoother only on resting footage, or with a cap on how far it may
move an arm (untested). Do not describe the combination as having no accuracy cost on moving animals. The
maintained byte_hyst is `CORE/deepstarnoodles/fused_arms/hysteresis.py`.

## AI judge: a negative result

From `ours_hc/aijudge/results.json` and `cost_per_judge_agent.json` (2026-11-26). The question was whether a
vision-language model can reject H9's wrong arms without ground truth.

- **Setup.** 120 val crops (stratified, seed 20261126), each shown with H9's arms drawn and numbered. Two Claude
  Opus judge agents per crop gave a verdict on each arm. A batch-index off-by-one meant only 110 crops (914 arms)
  were judged. At 8 px, 12.1% of these arms were wrong (101 false positives, 10 duplicates).
- **Result.** About one in three arms that a judge rejected was really wrong: reject precision 0.345 and 0.353,
  reject recall 0.342 and 0.378. Each judge also rejected 9-10% of the correct arms. Dropping the rejected arms
  lowered F1@8 on the judged crops from 0.7943 to 0.7657 (judge 1; difference -0.0286 [-0.0454, -0.0119]) and to
  0.7662 (judge 2; -0.0281 [-0.0436, -0.0129]). The judges agreed with each other (kappa 0.646) much more than with
  the ground truth (kappa 0.254 and 0.274).
- **Cost.** 24 agents, 282 calls, 20,523,110 input tokens and 243,317 output tokens.

The idea was dropped. Only the code and the aggregate results are here.

## What is not here, and why

- **The arm dataset.** The images and labels are in the gated Hugging Face dataset
  [`weertman/deepstarnoodles-data`](https://huggingface.co/datasets/weertman/deepstarnoodles-data). This folder
  therefore has no crops, no label files, and no file that holds ground-truth or predicted arm or keypoint
  coordinates: prediction files, per-crop internals, per-crop judge verdicts, split uid lists. The scripts can
  regenerate them from the dataset and the models.
- **The test split.** It stayed locked during the campaign and was read once per frozen candidate. Only aggregate
  test metrics are here.
- **Weights.** No checkpoints are included. H9 and D4 are published separately, as the GitHub release
  [`models-fused-20261212`](https://github.com/weertman/deepstarnoodles-inference/releases/tag/models-fused-20261212)
  and in the folder `fused/` of the gated Hugging Face model repository
  [`weertman/deepstarnoodles`](https://huggingface.co/weertman/deepstarnoodles/tree/main/fused). Hydra and the GRU
  tracer are in the same repository and in the GitHub release
  [`models-20261117`](https://github.com/weertman/deepstarnoodles-inference/releases/tag/models-20261117). Baseline
  and intermediate checkpoints are not published.
- **Images and video.** Figures, contact sheets, overlays and videos are withheld, because most of them show the
  animals. The scripts that made them are included.
- **Run artefacts.** Logs, caches, training-run folders, virtual environments, pod backups, pod connection records,
  and any file over 200 KB.

## Path tokens

Absolute paths from the author's machine were replaced by tokens:

| Token | Stands for |
|---|---|
| `$CAMPAIGN` | this campaign folder (originally under the repository's `RUNS/`) |
| `$DSN_REPO` | a DeepStarNoodles checkout |
| `$PY` | the Python interpreter of a separate local virtual environment |
| `$HOME`, `$HOME/.cache` | the author's home folder and its caches (for example torch hub weights) |
| `$SCRATCH` | temporary scratch folders of the agent sessions |
| `$MEDIA` | the mount point of the raw-video drive |

Paths under `/workspace/pb` are the RunPod pod layout and were kept (`harness/BRIEF.md`).

In shell scripts most tokens expand as environment variables if you export them. In Python and JSON files they are
plain text. To restore them, run this from this folder (GNU sed; put your own paths on the right):

```bash
find . -type f ! -path ./README.md -exec grep -lZE '\$(CAMPAIGN|DSN_REPO|SCRATCH|MEDIA)\b' {} + | xargs -0 -r sed -i -e 's#\$CAMPAIGN\b#/path/to/campaign#g' -e 's#\$DSN_REPO\b#/path/to/DeepStarNoodles#g' -e 's#\$SCRATCH\b#/path/to/scratch#g' -e 's#\$MEDIA\b#/path/to/media#g'
find . -type f ! -path ./README.md ! -path './methods/*' ! -name setup_env_local.sh -exec grep -lZE '\$PY\b' {} + | xargs -0 -r sed -i 's#\$PY\b#/path/to/python#g'
```

The second line skips `methods/` and `ours_hc/fusion/late/setup_env_local.sh`. There, `$PY` is the scripts' own
shell variable, not a token. `$HOME` paths point at raw videos and other repositories on the author's machine,
which are not part of this folder.

## How this was made

The campaign was run by Claude Code agents (Claude Opus 5.5) under the author's direction. Agents hill-climbed each
baseline and each track of our pipeline in rounds, and recorded every experiment in that track's ledger
(`LEDGER.md`, or `RESULT.md` in the temporal study). Other agents audited the frozen baselines (`methods/*/audit/`),
checked claims (`analysis/VERIFIED.md`, `ours_hc/checker/`, the temporal `VERIFY.md` files and the Addendum), and
ran the test readouts. Some hypotheses came from the author; the ledgers mark them as the user's. The workflows
are `harness/hillclimb_workflow.js` and `ours_hc/readout_workflow.js`. The ledgers are working notes. They are kept
as written, apart from the path tokens.
