# Fused network, stage 2: ledger (started 2026-11-21 10:50 PST)

Goal: move the fused network off its 8-px plateau (stage 1: 13 one-change tests within +-0.003 of 0.800) by attacking the
train/val generalisation gap (stage-1 D1: no-NMS F1@8 0.851 train vs 0.781 val). Full-length runs from scratch, one
hypothesis each. **Only single checkpoints count** (no weight averaging, no ensembles, no TTA), so stage 1's soups
(E34/E37) are not references; the single-checkpoint reference is **E22 = 0.8024 / 0.6084** (harness, F1@8 / F1@4).
Other val references: stage-1 chain 0.8201 / 0.608; published Hydra + tracer 0.8015 / 0.585; YOLO26s-pose base
0.7993 / 0.5964. Train only for fitting, val only for selection. No test file opened.

## Setup

- Code copied from `stage1/code` to `code/` (predictor and bench point to stage 2). Dense-target cache rebuilt with
  `code/targets.py --split train` (79 s, `cache/`, 11.7 GB; delete at the end).
- Control: **E25** (`stage1/runs/r3d_long_ep80`): same recipe (E11: YOLO26s trunk from e012, score from the final curve,
  score-aware matching, qtau 4), 80 epochs, same seed 20261120, Hydra's augmentation profile. Monitor ep 10-80:
  0.766 / 0.771 / 0.775 / 0.781 / 0.780 / 0.788 / 0.793 / 0.789 (no NMS, approximate scorer); ep 80 evalvar NMS5 tau 0.25
  0.7981 / 0.6089. Every stage-2 run is the E25 command plus one change (`code/launch.sh`), so differences vs E25 are
  the change plus seed-path noise (stage 1: about +-0.003).
- Note on (a): the stage-1 recipe already used Hydra's USB degradation (`--degrade-p 0.4` equivalent, natively
  >= 384 px crops) and Hydra's moderate photometric profile; the strong profile keeps the degradation and adds the rest.

## New code (stage 2)

- `data.py`: `Augmenter(profile="strong")`: scale 0.7-1.35 log-uniform + aspect jitter exp(+-0.15), shift +-32;
  brightness / contrast 0.65-1.35, saturation 0.6-1.4, per-channel colour cast 0.9-1.1, gray 12%, gamma 0.75-1.33;
  Gaussian blur p 0.3 (sigma 0.5-2); noise std U(0, 0.04); GPU JPEG p 0.3 (q 25-85); USB degradation p 0.4 as before;
  `occlude()`: 1-4 cutout boxes (24-96 px, avoiding the annotated support) p 0.5, and erasing of unannotated neighbouring
  stars (their ignore polygons) p 0.25, erased pixels become ordinary background. Check image `scratch/viz_aug.png`
  (dataset crops, internal).
- `net.py`: `trunk_w` (YOLO trunk init file), `s2heads` (geometry + landmark heads on a stride-2 neck: p4 x2 + a lateral
  from the trunk's stride-2 stem, two 3x3 blocks; embedding / anchor stay at stride 4; the refiner samples the stride-2
  maps).
- `train.py`: `--aug`, `--trunk_w`, `--s2heads`, `--distill w` (the published `hydra.pt`, frozen, bf16, run on the same
  augmented batch; its activated 10 geometry maps are a second target for Hydra's own loss, weight w, ignore regions
  excluded; embedding not distilled).
- `launch.sh`: the E25 command + extra args.

## Experiments

| # | hypothesis / one change | run | val (F1@8 / F1@4) | decision |
|---|---|---|---|---|
| P0 | pipeline check: `code/evalrun.sh` on E22's checkpoint (`stage1/best/r2d_ft_ctrl_ep008.pt`) | `runs/ref_e22/` | evalvar NMS5 tau 0.25 0.7998 / 0.6072 (= stage-1 ledger); sum-chosen NMS5 tau 0.26, harness 0.7996 / 0.6108 | stage-2 code and evaluation reproduce stage 1 |
| D0 | control train/val gap (`code/trainval_gap.py`, no NMS, approximate scorer, 1,000 train crops without augmentation vs val) on E25 ep80 | `runs/ref_e25/gap_ep080.txt` | train 0.870 / 0.753 vs val 0.790 / 0.619: **gap 0.080 at 8 px**; good-curve best score median 0.529 train vs 0.469 val | reference for (a) and (e) |
| A | **(a) s2a_strongaug**: `--aug strong` (see New code); 80 epochs, 5.9 h wall (paired with E on GPU0, ~1.0 s/step) | `runs/s2a_strongaug/{train.log,monitor.json,ep0{60,70,80}*}` | monitor ep 10-80: 0.761 / 0.765 / 0.776 / 0.775 / 0.780 / 0.786 / 0.789 / 0.792 (E25 0.766 / 0.771 / 0.775 / 0.781 / 0.780 / 0.788 / 0.793 / 0.789): slower start, same end. evalvar ep80 best@8 NMS6 tau 0.24 **0.8065 / 0.6145** (E25 ep80 0.7984 / 0.6067; ep60 0.8013 / 0.6143, ep70 0.8051 / 0.6163). **Harness ep80 NMS6 tau 0.24: F1@8 0.8064 (P 0.861, R 0.758), F1@4 0.6142**; @2/3/5/6 0.267 / 0.481 / 0.696 / 0.752; Chamfer median 2.60 px; group-macro 0.735; count MAE 1.87. ep70 NMS6 tau 0.26: 0.8003 / **0.6252**. Gap: train 0.859 vs val 0.792 (**0.067**) | **best single checkpoint so far** (+0.004 / +0.006 vs E22; +0.008 / +0.008 vs its control E25 at evalvar). The gap shrinks mostly because train fit drops; val gains are small. `best/` = this checkpoint |
| E | **(e) s2e_distill**: `--distill 1.0` (published Hydra on the same augmented batch, Hydra's loss on its activated maps as a second target); 80 epochs, 5.9 h wall (teacher costs ~nothing in wall time on the shared GPU) | `runs/s2e_distill/...` | monitor: 0.763 / 0.777 / 0.783 / 0.787 / 0.785 / 0.790 / 0.795 / 0.796 (ahead of E25 from ep 20 to 60 by +0.005-0.008, +0.007 at ep 80). evalvar ep80 best@8 NMS6 tau 0.24 0.8050 / 0.6097; ep60 0.8046 / 0.6120. Harness ep80 NMS5 tau 0.26 0.8033 / 0.6169; ep70 0.8033 / 0.6136. Gap: train 0.878 vs val 0.796 (0.082) | positive but small (+0.007 @8 vs E25 at evalvar, harness +0.001 / +0.009 vs E22). Raises train and val alike, does not close the gap |
| D1 | dense-map quality on val vs the published Hydra (`code/evaluate.py --quick`, val dense cache rebuilt with `targets.py --split val`): support Dice / embedding centroid acc / arm-base peak recall within 6 px / arm-tip recall / mouth / madreporite | `runs/{ref_e25,s2e_distill,s2a_strongaug}/dense_ep080.json` | E25: 0.642 / 0.895 / 0.777 / 0.774 / 0.905 / 0.880. **Distill: 0.629 / 0.898 / 0.829 / 0.798 / 0.929 / 0.904**. Strong aug: 0.640 / 0.903 / 0.766 / 0.761 / 0.857 / 0.928. Hydra: 0.686 / 0.904 / 0.842 / 0.832 / 0.952 / 0.964 | distillation moves the base / tip / landmark maps most of the way to Hydra (base recall +0.052, now 0.013 short of Hydra), support Dice drops slightly (soft support targets); strong aug leaves the maps where they were |
| B | **(b) s2b_in768**: YOLO trunk input 640 -> 768 from the start (`--insize 768`); 80 epochs, 5.4 h wall (paired with D) | `runs/s2b_in768/...` | monitor ep 10-80: 0.742 / 0.762 / 0.769 / 0.778 / 0.778 / 0.785 / 0.788 / 0.794 (behind E25 until ep 70). evalvar ep80 best@8 NMS5 tau 0.23 0.8012 / 0.5987; sum-chosen tau 0.26 0.7985 / 0.6096 (E25 0.7984 / 0.6067; 0.7963 / 0.6154); harness at tau 0.26 0.7990 / 0.6108. ep70 0.7968 / 0.6020 | **rejected**: null at 8 px, slightly worse at 4 px, 1.44x trunk FLOPs. The e012 trunk was fit at 640 and learns slower at 768 |
| D | **(d) s2d_s2heads**: geometry + landmark heads at stride 2 (`--s2heads 1`, +0.08 M params); 80 epochs, 5.4 h wall | `runs/s2d_s2heads/...` | monitor: 0.762 / 0.776 / 0.773 / 0.781 / 0.787 / 0.787 / 0.787 / 0.792. evalvar ep80 best@8 NMS6 tau 0.24 0.8024 / 0.6054; sum NMS5 tau 0.26 0.8003 / 0.6112; harness there 0.8015 / 0.6145. ep70 0.8007 / 0.6085 | **rejected**: within noise of E25 (+0.004 @8 at best@8, same @4). Finer base/tip maps do not change the arm curves' ends |
| D2 | dense-map quality (as D1) for B and D | `runs/{s2b_in768,s2d_s2heads}/dense_ep080.json` | stride-2 heads: support Dice 0.644, base / tip recall6 0.788 / 0.767, madreporite median error 1.0 px; 768 input: 0.643, 0.777 / 0.767 (E25 0.642, 0.777 / 0.774; distill 0.829 / 0.798) | resolution is not what limits the base / tip maps; Hydra's maps as soft targets (E) are |
| C | **(c) s2c_cocoinit**: YOLO trunk (layers 0-22) from COCO weights (`yolo26s-seg.pt`, COCO-seg; same backbone + PAN shapes as yolo26s-pose; no COCO-pose file is on disk and downloading was not needed) instead of e012 (the YOLO26s-pose baseline fit on train); 80 epochs, 5.4 h wall | `runs/s2c_cocoinit/...` | monitor: 0.682 / 0.708 / 0.740 / 0.757 / 0.773 / 0.776 / 0.781 / 0.783 (E25 0.766 ... 0.789). evalvar ep80 best@8 NMS5 tau 0.23 0.7974 / 0.5932; sum tau 0.26 0.7942 / 0.6044; harness there 0.7931 / 0.6057. ep70 0.7956 / 0.5951 | **effect recorded: -0.001 @8 / -0.014 @4 at the end** (at best@8; -0.002 / -0.011 sum-chosen), and far behind early (-0.084 at ep 10, -0.026 at ep 40). The e012 init is a head start, not a ceiling-setter: 80 epochs almost close the gap at 8 px; 4 px stays behind |
| F | **(a)+(e) s2f_strong_distill**: `--aug strong --distill 1.0` (the two positive changes together; the only non-single-hypothesis run); 80 epochs, 5.6 h wall | `runs/s2f_strong_distill/...` | monitor: 0.764 / 0.770 / 0.774 / 0.778 / 0.783 / 0.787 / 0.791 / 0.788; @4-best monitor 0.582 ... 0.630 (highest of the campaign at ep 50-80). evalvar ep80 NMS5 tau 0.25 **0.8043 / 0.6224** (both the @8 and the sum choice). **Harness ep80: F1@8 0.8033 (P 0.868, R 0.747), F1@4 0.6211**; @2/3/5/6 0.267 / 0.487 / 0.701 / 0.754; Chamfer median 2.57 px; group-macro 0.732; count MAE 1.96. ep70 0.7975 / 0.6244; ep60 0.8018 / 0.6145. Gap: train 0.859 vs val 0.788 (0.071). Dense: support Dice 0.632, base / tip recall6 0.832 / 0.788 (distillation's map gain kept) | not additive at 8 px (below (a) alone, 0.8064); best 4-px single checkpoint with F1@8 >= 0.80 (+0.013 @4 vs E22). Kept as `best/config_at4_strong_distill.json` |
| D3 | dense quality (as D1) for C | `runs/s2c_cocoinit/dense_ep080.json` | support Dice 0.645, base / tip recall6 0.773 / 0.759, mouth 0.952 | COCO init ends with maps like E25's |
| S1 | speed of `best/` (`code/bench.sh best/config.json s2best`, interleaved with the YOLO26s-pose base, 2 reps; GPU0 otherwise idle) | `runs/bench_s2best_{1,2}.json`, `runs/bench_yolo_base_s2best_{1,2}.json` | **ours b1 p50 7.5 ms (133 crops/s), b16 206 / 206, b32 214 / 219 crops/s; YOLO base b1 14.0-14.3 ms (61-62), b16 85 / 82, b32 84 / 81** | same network as stage 1 (14.28 M params, 52.5 GFLOPs): 2.2-2.7x YOLO base |

Harness verification of `best/` (`best/predictor.py` + `best/config.json` -> `run_predictor.py` -> `score.py`, rerun from the
copied checkpoint): F1@8 0.8064 (P 0.861, R 0.758; TP/FP/FN in `best/val_score.json`), F1@4 0.6142 (`best/val_score_tols.json`).

## Summary (all val; harness = `run_predictor.py` + `score.py`; single checkpoints only)

| run | one change | harness F1@8 / F1@4 (val-chosen NMS, tau) | evalvar best@8 | train/val no-NMS @8 |
|---|---|---|---|---|
| E22 (stage-1 single best) | E11 30 ep + 8-ep fine-tune | 0.8024 / 0.6084 (5, 0.25) | 0.8008 / 0.6025 | |
| E25 control (80 ep) | none | (evalvar sum 0.7963 / 0.6154) | 0.7984 / 0.6067 | 0.870 / 0.790 |
| **A** | (a) strong augmentation | **0.8064 / 0.6142** (6, 0.24); ep70 0.8003 / 0.6252 | **0.8065** / 0.6145 | 0.859 / 0.792 |
| B | (b) 768 input | 0.7990 / 0.6108 (5, 0.26) | 0.8012 / 0.5987 | |
| C | (c) COCO trunk init | 0.7931 / 0.6057 (5, 0.26) | 0.7974 / 0.5932 | |
| D | (d) stride-2 geometry heads | 0.8015 / 0.6145 (5, 0.26) | 0.8024 / 0.6054 | |
| E | (e) Hydra map distillation | 0.8033 / 0.6169 (5, 0.26) | 0.8050 / 0.6097 | 0.878 / 0.796 |
| F | (a) + (e) | 0.8033 / **0.6211** (5, 0.25) | 0.8043 / 0.6224 | 0.859 / 0.788 |

## What stage 2 shows

1. **Best single checkpoint: A (strong augmentation, ep 80), harness F1@8 0.8064 / F1@4 0.6142** (E22 0.8024 / 0.6084: +0.004 /
   +0.006). Best 4-px checkpoint with @8 >= 0.80: F (strong aug + distillation) 0.8033 / 0.6211. The stage-1 chain (0.8201 /
   0.6080) is still 0.014 ahead at 8 px; at 4 px every stage-2 run except B and C is ahead of it. Same 14.28 M-parameter,
   52.5-GFLOP network: 7.5 ms at batch 1, 206-219 crops/s at batch 16-32 (2.2-2.7x YOLO26s-pose base).
2. **The 8-px plateau did not move by more than ~+0.008 against its own control** (E25, same seed and length): A +0.008, E +0.007,
   D +0.004, B +0.003, C -0.001 (evalvar best@8). With stage 1's ~+-0.003 seed-path noise, A and E are probably real but small;
   B, C, D are null. Nothing here is a step change.
3. **The generalisation-gap reading is only partly right.** Strong augmentation closed the train/val gap (0.080 -> 0.067) mostly by
   lowering the train fit (0.870 -> 0.859); val moved +0.002 (monitor). Distillation raised train and val alike (gap 0.082). So the
   val misses are not mainly memorisation that regularisation can trade away; they look like val-specific difficulty (crowded
   parallel arms, low-contrast crops, as in stage 1's anatomy) or label ambiguity the network cannot learn from 4,062 crops.
4. **Pose maps (arm base / tip):** only distillation moved them: base peak recall within 6 px 0.777 -> 0.829 (Hydra 0.842), tip
   0.774 -> 0.798 (Hydra 0.832), mouth 0.905 -> 0.929, madreporite 0.880 -> 0.904. Stride-2 heads and 768 input did not (base
   0.788 / 0.777). Median base error is 6.1-6.3 px for every model, Hydra included, against 3.0 px at the tip: the base label
   itself is less precise, which also explains why 8-not-4 matches fail at the base end.
5. **Starting point:** the e012 trunk (YOLO26s-pose fit on train) is mostly a head start; from COCO the network is 0.08 behind at
   ep 10 and 0.006 behind at ep 80 (8 px, monitor), 0.014 behind at 4 px (evalvar).
6. Combining A and E is not additive at 8 px (0.8033 vs 0.8064), but gives the best 4-px numbers of the campaign (monitor 0.630,
   harness 0.6211). Picture: `curves.png` (val monitor vs epoch, all runs and the control).

## Next (not run; budget)

- Seeds: A, E and F are within ~2x the seed noise of each other; a second seed of A and of F (5.5 h each) would settle the ranking.
- Distillation of Hydra's embedding (relational) and of its trunk features into the YOLO trunk, which the map distillation leaves out.
- Score / ranking remains the largest miss class (stage 1); stage 2 did not target it.

## Files

`code/` (copied from stage 1, then): `data.py` (strong profile, `occlude`), `net.py` (`trunk_w`, `s2heads`), `train.py` (`--aug`,
`--trunk_w`, `--s2heads`, `--distill`), `launch.sh` (E25 command + one change), `evalrun.sh` (evalvar sweep -> config -> harness ->
score -> tols), `trainval_gap.py` (D0), `plot_curves.py` (`curves.png`); `predictor.py` / `bench.sh` point to stage 2.
`runs/<run>/`: `train.log`, `monitor.json`, `ep0{60,70,80}.pt` and their `_evalvar/_config/_choice/_preds/_score/_tols` files,
`gap_ep080.txt`, `dense_ep080.json` (earlier snapshots and `last.pt` deleted). `runs/ref_e22`, `runs/ref_e25`: pipeline check and
control diagnostics. `best/`: `predictor.py`, `config.json` (A ep80, NMS 6, tau 0.24), `s2a_strongaug_ep080.pt`, `val_preds.json`,
`val_score.json`, `val_score_tols.json`; `config_at4_strong_distill.json` + `s2f_strong_distill_ep080.pt` + `*_at4_strong_distill.json`
(F). `scratch/`: `viz_aug.py` / `viz_aug.png` (augmentation check, dataset crops, internal), smoke and dense-eval scripts.
**`cache/` (13 GB dense targets) deleted at the end**; rebuild with `code/targets.py --split train` (79 s) and `--split val` before
any further training or `evaluate.py`. Nothing left running. No test file opened.
GPU use: GPU0 only (GPU1 was busy with other users' jobs throughout), six 80-epoch runs in three pairs (5.4-5.9 h each pair,
~1.0 s/step per run, 9.5-15.3 GB each), evals and the bench ~1 h; 10:50 2026-11-21 to 04:05 2026-11-22 (~17.3 h wall).
