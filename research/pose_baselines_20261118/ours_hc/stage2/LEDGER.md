# Stage 2 setup ledger (2026-11-20, 15:00-17:45 PST, GPU1 = RTX A6000 shared with one ~17%-util lab job)

Val (478 crops) only for scoring; every fitted part fitted on train1000; tracer fine-tunes trained on the 4,062 train
crops only. No test file opened (the copied cache scripts run on `splits/`, which has no test index).
All rows are also in `results.jsonl` (full metrics at 2-8 px, timings, params). Chain = WIDE trace + refitted
rescore/pair NMS (thr 0.65, dup 0.4) + refitted EndFix; plain = checkpoint params (invalid-seed 0.6) decode.

| # | run (runs/...) | what | chain F1@8 | chain F1@4 | chain F1@2 | plain F1@8 | plain F1@4 | decision |
|---|---|---|---|---|---|---|---|---|
| R0 | published_norefit | published tracer, stage-1 pickles (no refit) | 0.8203 | 0.6091 | 0.2546 | 0.8015 | 0.5853 | = stage-1 cache replay exactly |
| R1a | (first published_refit row) | refit; EndFix train rows from the vectorised GPU features | 0.8205 | 0.6078 | 0.2550 | 0.8015 | 0.5853 | superseded: two EndFix base regressors differed (n_iter 136 vs 97); shows refit-feature noise ~0.001 |
| R1 | published_refit | refit with the reference basefix features (fit_basefix logic) | **0.8203** | **0.6091** | 0.2546 | 0.8015 | 0.5853 | **reproduces stage 1 exactly**; all 7 refitted models identical to the stage-1 pickles |
| R1g | published_refit_grid | R1 + `--grid` | best 0.8205 (0.65/0.3) | best 0.6107 (0.75/0.3) | | | | surface flat, as in stage 1 |
| F1 | ft_check_2x2000_e1 | fine-tune, FIXED cache (train_cache) + output augmentation, 2000 upd, lr 3e-5, rollout 0.3 | 0.8136 | 0.5996 | 0.2459 | 0.8023 | 0.5828 | degrades: chain -0.0067 [-0.0108,-0.0031] @8, -0.0095 [-0.0164,-0.0032] @4 |
| F2 | ft_check_2x2000_e2 | same, 4000 upd | 0.8168 | 0.5943 | 0.2336 | 0.7992 | 0.5680 | degrades more at 4 px: chain -0.0148 [-0.0235,-0.0061]; plain -0.017 @4 |
| F3 | ft_refresh_g31_1x2000 | fine-tune on ONE refreshed generation (g0031: pixel aug + Hydra rerun), --no-augment, 2000 upd, seed 20261120 | 0.8170 | 0.6076 | 0.2542 | 0.8040 | 0.5883 | chain -0.0033 [-0.0070,+0.0002] @8, -0.0015 [-0.0066,+0.0039] @4; plain +0.0025 / +0.0030 |
| F3g | ft_refresh_g31_1x2000_grid | F3 + `--grid` | best 0.8172 (0.6/0.4) | best 0.6113 (0.75/0.3) | | | | re-tuning thr/dup does not recover the 8-px delta |
| F4 | ft_refresh_g31_1x2000_s2 | F3 with trainer seed 20261121 | 0.8177 | 0.6067 | 0.2543 | 0.8033 | 0.5888 | chain -0.0026 [-0.0064,+0.0009] @8, -0.0024 [-0.0072,+0.0020] @4; plain +0.0019 / +0.0035 |
| X | INVALID_LEAKY_published_tracer_hydra_epoch060 | published tracer on MODELS/hydra/epoch_060.pt outputs (tests the --hydra cache path) | (0.8622) | (0.7087) | | (0.8540) | (0.6929) | **INVALID**: epoch_060 was trained on an older July split (train 3999 / val 471 per its stored config), so val crops were probably training images. Caches deleted; eval_tracer.py now refuses a Hydra whose config lacks the frozen train_index_sha256 |
| S | smoke_refreshed | finetune_refreshed.sh 2 cycles x 30 updates | | | | | | driver works end to end (generation, prefetch, resume, per-cycle val) |

Deltas are paired group bootstraps (`boot.py`, 180 split groups, 2000 draws) against R1.

Reading: the trainer's recipe with unchanged loss does not move val at 2000 updates beyond noise when it is fed
refreshed generations (the published recipe): the plain decode gains +0.002-0.0035 (p(<=0) 0.08-0.17) and the stage-1
chain loses 0.0026-0.0033 at 8 px (p(<=0) 0.92-0.97, CI touching 0) and 0.0015-0.0024 at 4 px (inside noise), the
same sign in two seeds. Training on the FIXED cache (un-augmented train crops, which Hydra fits almost perfectly)
clearly degrades, worst at 4 px. Seed-to-seed spread of one 2000-update fine-tune: ~0.001 in chain F1.

## Stage 2 frozen (integrator, 2026-11-21 01:35 PST)
`final/` = D_hydra's 4-Hydra D4 ensemble maps (ens4e120_tta8) + published tracer + stage-1 chain refit on those
train1000 maps + B_heads' 4 QualHeads averaged into the arm score (thr 0.65). End to end on val (run_predictor +
score.py): P8 0.9124 R8 0.7634 F1@8 0.8313, F1@4 0.6414 (stage 1 0.8201 / 0.6080; YOLO26s-pose 0.7993 / 0.5964).
Published-weights-only alternative `final/config_published_tta8.json`: 0.8229 / 0.6247. Details, ablations, cost:
`integ/LEDGER.md`, `final/ablation_val.json`, `final/e2e/`.
