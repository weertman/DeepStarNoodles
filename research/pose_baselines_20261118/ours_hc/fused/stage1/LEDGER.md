# Fused network, stage 1: ledger (round 1 started 2026-11-20 18:20)

One network trained end to end: trunk + lite FPN + Hydra's 18 dense channels (Hydra's targets and losses) + an
arm-anchor heatmap + the design-C arm head (proposals -> cubic B-spline -> parallel refiner -> score). No frozen
Hydra, no GRU tracer, no stage-1 post-processing (no rescorer, no pair NMS, no EndFix). Trained on train only
(4,062 crops), selected on val only (478 crops). No test file opened. GPU0 only (shared with stage-2 jobs that use
25-43 GB and 100% utilisation of GPU0, so all timings are under contention), CPU taskset -c 48-63.

Targets to beat (val): stage-1 chain 0.8201 / 0.6080 (F1@8 / @4); stage 0 0.809 / 0.598; YOLO26s-pose base
0.7993 / 0.5964 (76 crops/s on an A5000 pod, 11 M params); published Hydra 91 M params.

## Build (round 1)

- `code/targets.py`: Hydra's own `rasterize_targets` on the split's shapes JSON (exact HydraDenseDataset targets:
  checked on 6 train crops, max error = uint8 quantisation, identical instance maps), cached unaugmented as uint8
  (`cache/train_dense_u8.npy` 10.6 GB, `cache/train_inst_i8.npy`, val likewise).
- `code/data.py`: GPU affine per batch (rotation +-180, scale 0.85-1.15, shift +-16, h-flip 0.5) applied to the
  image and the dense targets (support re-binarised at 0.5, tangent vectors rotated by the affine and renormalised,
  progress normalised-interpolated, instances/ignore nearest), Hydra's ignore semantics; Hydra's "moderate"
  photometric profile (brightness/contrast/saturation, gamma, gray 8%, blur 15%, noise 0.015) and its USB degradation
  (p 0.4 on natively >= 384 px crops) on the GPU.
- `code/net.py`: trunk (DINOv3 ConvNeXt-T, LVD-1689M weights; or YOLO26s backbone+PAN, layers 0-22 of e012 = the
  YOLO26s-pose baseline fit on train only, input resized to 640) -> LiteFPN (128 ch at strides 8-32, 96 ch at
  stride 4) -> 4 Hydra-style residual heads (64 hidden) at stride 4: geometry (support, centreline, dx, dy, progress,
  base, tip), landmarks (3), embedding (8), anchor (1). Arm head (3.98 M): proposals = top-48 anchor peaks + top-16
  tip-heat peaks (type flag), 9x9 window init MLP -> 10 control points, 2 refiner iterations (sample p4 + 19 detached
  dense activations + p8 at 32 points, 1-D conv stack, cross-arm self-attention, offsets <= 8 px projected on the
  control points), score MLP. The dense activations enter the arm head detached, so the dense maps are trained only
  by Hydra's losses.
- `code/losses.py`: Hydra's `hydra_loss` imported unchanged (support BCE+Dice+area, centreline focal x3, vectors +
  progress L1, landmark/endpoint peak-weighted MSE x10); Hydra's discriminative embedding loss (vectorised copy,
  same terms), weight 0.5 with Hydra's 4-epoch ramp; all at 512 px like Hydra.
- Arm losses (stage-0 lessons applied): anchor heat CenterNet focal at the arc mid point; set A = GT arms with
  anchors at a random arc fraction U(0.3, 0.7) + N(0, 3 px) and at the jittered GT tip (type 1); set B = the
  network's own proposals, geometry for any proposal within 4 px of a GT arm (nearest arm); geometry per stage
  (0.25 / 0.75 / 1.0) = (Chamfer + 2 x base + tip + 0.25 x ordered L2) / 8; score = quality focal, Hungarian
  one-to-one on final Chamfer <= 8 px, sharper target exp(-Chamfer / 2 px).
- `code/train.py`: AdamW (heads 4e-4; DINO trunk 5e-5 with stage lr decay 0.8, YOLO trunk 2e-4), wd 0.01, 500-step
  warm-up, cosine to 3%, batch 16, bf16 autocast, EMA 0.999 (evaluated), OOM guard (skips a batch).
- `code/evaluate.py`: end to end from val images; tau swept with no NMS and with the built-in 7-px Chamfer NMS,
  chosen by F1@8 and by F1@4; `hc.score` at 2-8 px; stage-0 diagnostics; missed-arm breakdown; oracle GT anchors;
  dense quality vs the published Hydra (support Dice, peak recall within 6 px, embedding centroid accuracy).
- `code/predictor.py`: harness interface, everything on the GPU (NMS vectorised over the batch).

## Experiments

| # | what | command / output | result | decision |
|---|---|---|---|---|
| E0 | smoke tests (320/1600 train crops, <= 100 steps) on both trunks | scratch, deleted | run; DINO-T 10.5 GB peak, YOLO 9.2 GB; 1.0-1.5 s/step at batch 16 on the shared GPU0 | full runs |
| E1 | **t1_dino**: DINO-T, 24 epochs planned, qtau 2 (sharper score target) | `runs/t1_dino/train.log`, `eval_ep008_quick.json` | killed at ep 9 (GPU0 contention: 2.3 s/step, would end after the round). Val ep 8: no NMS F1@8 0.476 (P 0.41 / R 0.56); NMS7 tau 0.10 0.725; a usable curve exists for 87.1% of GT arms but only 57% are scored >= tau; oracle GT anchors 0.908 | score separation fails; restart shorter with stage 0's qtau 4 |
| E2 | **y1_yolo**: YOLO26s trunk, same recipe | `runs/y1_yolo/train.log`, `eval_ep008_quick.json` | killed at ep 9. Val ep 8: no NMS 0.501, NMS7 0.750 (tau 0.15, @4 0.587); usable curve 90.0% (stage 0 final: 86.1%), oracle 0.910 / @4 0.700 | YOLO trunk learns faster than DINO-T at equal steps (val and train Chamfer, Hydra loss) |
| E3 | **t2_dino_q4**: DINO-T, 12 epochs (3,036 steps), qtau 4; 56 min wall, 0.94 GPU-h (GPU0 shared with my E4 and stage-2 jobs) | `runs/t2_dino_q4/{train.log,eval_ep012_ktip16.json,eval_ep012_ktip0.json}` | no NMS: F1@8 0.494 (tips on) / 0.639 (tips off at inference); **NMS7 tau 0.18: 0.7459 / @4 0.4982** (tips on), 0.7476 / 0.5026 (off). Oracle 0.909 / 0.658 | DINO-T below YOLO at this schedule and 2.4x the params: drop for now |
| E4 | **y2_yolo_q4**: YOLO26s trunk, 12 epochs, qtau 4; 56 min wall, 0.94 GPU-h | `runs/y2_yolo_q4/{train.log,eval_ep012_ktip16.json,eval_ep012_ktip0.json}`, `fp_ep003.json` | no NMS: 0.513 (tips on) / **0.660 / 0.490 (tips off, tau 0.21)**; **NMS7 tau 0.21: P/R/F1@8 0.8245/0.7517/0.7864, @4 0.6134/0.5593/0.5851** (tips off 0.7797 / 0.5804); chosen for @4 (tau 0.25): 0.738 / 0.591. Oracle 0.907 / 0.697 | current best (with the built-in NMS); below stage 0 (0.809/0.598), YOLO base (0.799/0.596) and the stage-1 chain (0.820/0.608) |
| E5 | E4 through the harness: `best/predictor.py` + `best/config.json` -> `run_predictor.py` -> `score.py` | `best/val_preds.json`, `best/val_score.json` | **F1@8 0.7872 (P 0.8249, R 0.7528), @4 0.5846**; F1 @2/3/5/6 0.238/0.444/0.665/0.721; matched Chamfer median 2.70 px; group-macro F1 0.715; count MAE 2.02 (bf16 + channels_last: +0.0008 vs E4) | — |
| E6 | speed: `code/bench.sh` (harness `--bench`, 160 val crops, batch 1/16/32), interleaved with the YOLO26s-pose base predictor (`methods/yolo_pose/final`, config_base, yolo venv), 2 reps, GPU0 shared at 100% util | `runs/bench_y2nms7_{1,2}.json`, `runs/bench_yolo_base_y2nms7_{1,2}.json` | **ours b16 137 / 91 crops/s (7.3-11.0 ms/crop), b32 142 / 103; YOLO base same slots b16 28 / 38, b32 38 / 37**; batch-1 p50 27-28 ms vs 37-38 ms | >= 2.4x YOLO base end to end in the same slots |
| E7 | size: harness `complexity.py` | `best/complexity.json` | **13.77 M params** (trunk 9.02, arm head 3.98, FPN + dense heads 0.77), **50.9 GFLOPs/crop** (YOLO26s-pose 11 M / 36; Hydra 91 M / 259), 55 MB weights | 6.6x fewer params than Hydra |
| E8 | **y3_yolo_match**: E4 + score-aware one-to-one matching (Hungarian maximises exp(-C/4) x the network's own score, the TAL / YOLO26 align-metric idea), one change; 39 min wall alone-ish (0.8 s/step), 0.65 GPU-h | `runs/y3_yolo_match/{train.log,eval_ep012_ktip16.json,eval_ep012_ktip0.json}` | val monitor no NMS @8 already 0.722 at ep 3 (E4: 0.496). **No NMS, tips off, tau 0.25: P/R/F1@8 0.816/0.712/0.7603, @4 0.615/0.536/0.5727; dup 9.3 per 100** (E4: 0.660 / 0.490, dup 50); @4-chosen tau 0.30: 0.727 / 0.578. NMS7 tau 0.21: 0.7890 / 0.5737 (tips off), 0.7883 / 0.5755 (tips on); NMS7 @4-chosen tau 0.25: 0.780 / 0.589. Oracle 0.914 / 0.707. Dense maps unchanged (support Dice 0.627, tip recall 0.702) | **confirmed: the one-to-one score becomes learnable (+0.10 @8, +0.08 @4 with no NMS)**; with NMS7 it ties E4 (+0.003 @8, -0.010 @4, within noise). New recipe base for round 2; `best/` stays E4 + NMS7 (higher @8 + @4 sum) |

## Diagnostics on val (`evaluate.py`; verifier definitions as in stage 0)

| | E4 NMS7 tau 0.21 | E4 no NMS, tips off, tau 0.21 | E4 oracle GT anchors | E3 NMS7 tau 0.18 | stage 0 no NMS |
|---|---|---|---|---|---|
| F1 @2 / 3 / 4 / 5 / 6 / 8 | 0.239 / 0.447 / 0.585 / 0.665 / 0.721 / **0.786** | 0.212 / 0.381 / 0.490 / 0.556 / 0.606 / 0.660 | 0.301 / - / 0.697 / - / - / 0.907 | 0.174 / 0.357 / 0.498 / 0.602 / 0.668 / 0.746 | 0.244 / 0.461 / 0.598 / 0.687 / 0.747 / 0.809 |
| P / R @8 | 0.825 / 0.752 | 0.598 / 0.737 | | 0.760 / 0.732 | 0.853 / 0.770 |
| duplicate pairs per 100 predictions | 1.69 | 50.2 | | 5.09 | 3.07 |
| base offset mean px (+ = out along the arm) | +0.20 | +0.13 | +0.20 | -0.12 | 0.00 |
| recall, no-tip arms (n 596) | 0.317 | 0.310 | 0.730 | 0.310 | 0.258 |
| recall, arms < 40 px (n 352) | 0.523 | 0.500 | 0.787 | 0.418 | 0.406 |
| GT arms with a proposal curve within 8 px / and scored >= tau | 0.895 / 0.655 (tips on, tau 0.25) | 0.850 / 0.759 | | 0.882 / 0.555 (tips on, tau 0.25) | 0.861 / 0.792 |

Dense quality on val against the published Hydra (same crops; `dense_*` in the eval JSONs): support Dice 0.628
(YOLO trunk) / 0.620 (DINO-T) vs Hydra 0.686; arm-tip peak recall within 6 px 0.705 / 0.596 vs 0.832; base 0.701 /
0.607 vs 0.842; mouth 0.857 / 0.810 vs 0.952; madreporite 0.916 / 0.831 vs 0.964; anus 0.812 / 0.859 vs 0.846;
embedding centroid accuracy 0.892 / 0.892 vs 0.904. After 12 epochs the dense heads are clearly behind Hydra's 194.

False positives (`code/fp_breakdown.py`, E4 at ep 3 and ep 6, no NMS): at ep 6, tau 0.25, tips on: 3,009 TP, 3,454
duplicates (2,615 from tip proposals), 531 junk; tips off: 2,853 TP, 720 duplicates, 302 junk. Among GT arms with two
or more good curves, the top-scored curve is also the best-localised one only 40% (tips on) / 54% (tips off) of the time.

## What round 1 shows

1. **Speed and size goals are met** by the YOLO-trunk network (13.8 M params, 51 GFLOPs, 91-142 crops/s at batch
   16-32 vs 28-38 for YOLO26s-pose base in the same GPU slots). **The accuracy goal is not met yet**: best val F1 0.787 /
   0.585 (with the built-in 7-px NMS), against stage 1's 0.820 / 0.608.
2. **The score is the bottleneck, not the proposals or the curves.** Proposals now cover 89.5% of GT arms (stage 0
   86.1%) and no-tip and short-arm recall are the best so far (0.317 / 0.523 vs stage 0's 0.258 / 0.406), but without NMS
   precision collapses (dup 50-84 per 100). Cause: set-B geometry is now supervised for every on-arm proposal (stage-0
   lesson 2), so several near-identical good curves exist per arm, while the score target is a one-to-one Hungarian
   match on Chamfer, which picks one of those near-identical curves essentially at random. The network cannot learn
   which one will be chosen, so all of them get mid scores. Tip proposals make this worse (most of the duplicates) and
   add only 4-5% unique coverage. E8 confirmed the fix used by TAL / YOLO26: match on quality x the network's own score,
   so the choice is consistent with what the network predicts (no-NMS F1@8 0.660 -> 0.760, duplicates 50 -> 9 per 100).
3. **qtau 2 (sharper target) hurt in E1/E2**: matched targets are <= 0.37, the quality-focal modulating term makes the
   score loss tiny. E3/E4 used stage 0's qtau 4. To help @4, rank by a localisation-aware score in a way that keeps the
   range (e.g. target exp(-C/4) with the score-aware matching above), rather than shrinking tau.
4. **YOLO26s trunk > DINOv3 ConvNeXt-T** at 12 epochs on every number (0.786 vs 0.746 @8, 0.585 vs 0.498 @4, oracle
   @4 0.697 vs 0.658, tip/base recall), with 2.4x fewer parameters. The e012 init already encodes arms. DINO-T is
   dropped unless a longer schedule changes the picture.
5. **Undertrained**: 12 epochs (3,036 steps) vs Hydra's 194; the oracle-anchor ceiling is 0.907 / 0.697 (stage 0 with
   Hydra-B features: 0.950 / 0.784) and the dense heads trail Hydra. The val monitor was still rising for YOLO at ep 12
   (ep 6 0.514 -> ep 12 0.516 no-NMS, but loss and Chamfer were still falling). A 24-48 epoch run is the obvious second
   axis once the score is fixed.

## Next (round 2)

1. E8's score-aware matching is the new base (no-NMS 0.760 / 0.573). The remaining gap to stage 1 (0.820 / 0.608) is
   now mostly training length and ranking: the oracle ceiling (0.914 / 0.707) and the dense maps trail Hydra-B, and
   only 74% of arms have a good curve scored >= tau although 85-89% have a good curve. First run: E8 recipe, 24-36
   epochs (YOLO trunk, ~0.8-1.2 s/step on GPU0 -> 1.5-3 h).
2. One change at a time on the YOLO trunk: Ktip 0 in training; 24 epochs (about 1 h alone at 1.2 s/step if GPU0 is
   quieter, 2 h when shared); geometry for set-B only within ~8 px of the mid point (stage 0's rule) as an alternative
   duplicate fix; score from the final curve (one more attention layer after the last iteration).
3. Keep the tau / NMS choice on val by both @8 and @4 (`evaluate.py` reports both).

## Files

`code/`: `targets.py`, `data.py`, `net.py`, `losses.py`, `train.py`, `evalcore.py`, `evaluate.py`, `fp_breakdown.py`,
`predictor.py`, `bench.sh`. `best/`: `predictor.py` (wrapper), `config.json` (E4, NMS7, headline), `config_e8_nonms.json` (E8, no NMS, tips off, tau 0.25; `y3_yolo_match_ep012.pt`), `config_nonms.json`
(no NMS, tips off), `y2_yolo_q4_ep012.pt`, `val_preds.json`, `val_score.json`, `complexity.json`. `cache/`: dense
targets (13 GB; delete when the campaign ends). Killed runs keep only `ep008.pt`.
GPU use in round 1: about 5.2 GPU-h wall on the shared GPU0 (E1/E2 2 x 1.15 h, E3/E4 2 x 0.94 h, E8 0.65 h, evals and benches
about 0.4 h), peak 10.5 GB per training run, never more than 2 training runs at once (<= 21 GB).

# Round 2 (started 2026-11-20 21:47; GPU0 now free of the stage-2 job, which moved to GPU1; my two runs together 24 GB)

## Error anatomy of E8 on val (`code/missed.py`, E8 ep12, tips off, tau 0.25, no NMS) — E9

`runs/y3_yolo_match/missed_tau025_nms0.json`. 4,801 GT arms, 3,416 matched at 8 px, 1,385 missed:

| missed because | n | share | notip / short<40 / other |
|---|---|---|---|
| a curve within 8 px exists but every such curve scores < tau (median best score 0.20 vs tau 0.25) | 552 | 40% | 157 / 36 / 359 |
| anchor on the arm, but no curve within 8 px: GT side dominates (curve truncated) | 242 | 17% | 69 / 4 / 169 |
| same, pred side dominates (overshoot / wrong path) | 265 | 19% | 115 / 25 / 125 |
| no proposal anchor within 10 px of the arm | 215 | 16% | 81 / 29 / 105 |
| good scored curve removed by matching to another GT arm | 111 | 8% | |

False positives (769): 248 duplicates of a TP, 330 near a GT arm (8-16 px), 191 junk.
**Matched at 8 but not at 4 px (843 arms, 18% of GT): the base end dominates** — median base-end error 9.9 px
(61% > 8 px) vs tip-end 5.4 px (40% > 8 px); arms matched at 4 px still have a median base-end error of 5.5 px.
Reading: (1) ranking (low score) is still the largest loss; (2) curve ends, especially the base, are what separate @8
from @4; the refiner samples features only on the current curve, so a truncated end cannot see where the arm really
continues. Hypotheses: longer training (E10), score from the final curve (E11), refiner sees past both ends (E12).

## Round 2 experiments (YOLO26s trunk throughout; GPU0 was shared with other agents' TTA-cache / eval jobs for most of the round, 0.6-2.9 s/step)

All val numbers from `evaluate.py` (paper matcher `hc.score`, end to end from images, no stage-1 post-processing);
"fine" = tau swept in 0.02 steps (0.17-0.33) with ktip 16 at inference. NMS = the network's built-in Chamfer NMS.

| # | what (one change) | output | val (F1@8 / F1@4) | decision |
|---|---|---|---|---|
| E10 | **r2a_e8_ep30**: E8 recipe, 30 epochs (7,590 steps) instead of 12; 2.1 h wall, ~2.1 GPU-h shared | `runs/r2a_e8_ep30/{eval_ep030_ktip0,eval_ep030_ktip16,fine_ep030_ktip16}.json` | no NMS (ktip 0, tau 0.25): P/R 0.826/0.723, **0.771 / 0.592** (E8 0.760 / 0.573), dup 8.9/100; **NMS5 tau 0.23 (ktip 16): P/R 0.848/0.750, 0.796 / 0.600**; @4-chosen NMS5 tau 0.29: 0.771 / 0.612. Oracle 0.919 / 0.718. Dense: support Dice 0.636, tip recall 0.734, base 0.750, mouth 0.881, emb acc 0.895 (Hydra 0.686 / 0.832 / 0.842 / 0.952 / 0.904); notip recall 0.28-0.36, short<40 0.45-0.54 | longer training helps (+0.011 / +0.019 no NMS; +0.007 / +0.015 with NMS vs E8), but far less than the 2.5x steps suggested; dense maps still trail Hydra |
| E11 | **r2b_sfinal_ep30**: E10 + score read from features sampled along the FINAL curve (one more refiner block with cross-arm attention, offsets discarded; +0.51 M params); 2.2 h | `runs/r2b_sfinal_ep30/...` | no NMS (ktip 16, tau 0.25) 0.777 / 0.590; **NMS5 tau 0.23: P/R 0.848/0.755, 0.799 / 0.596**; @4-chosen 0.776 / 0.612. Oracle 0.919 / 0.750. Val monitor ep 6/12/18/24/30: 0.750/0.763/0.775/0.777/0.781 vs E10 0.744/0.762/0.768/0.774/0.775 | +0.003 @8, -0.004 @4 at the chosen point: within noise. Kept (slightly better monitor every epoch) as the fine-tune base |
| E12 | **r2c_ft_ext6**: E11 ep30 + 8 epochs at 0.3x lr (warm-up 100, cosine), refiner (and score block) also samples 6 points extrapolated 3 px apart past each curve end (tests "truncated ends cannot see the arm") | `runs/r2c_ft_ext6/fine_ep008_ktip16.json` | NMS5 tau 0.23: 0.798 / 0.599; @4-chosen (tau 0.31) 0.760 / 0.609; oracle 0.918 / 0.741; monitor ep 4 0.777 (control 0.784) | **rejected**: no gain over its control at @8 or @4 (base error not fixed by seeing past the end) |
| E13 | **r2d_ft_ctrl**: control for E12 (same fine-tune, no extension) | `runs/r2d_ft_ctrl/{fine_ep008_ktip16,missed_tau023_nms5_ktip16}.json` | **NMS5 tau 0.23: P/R 0.846/0.759, 0.800 / 0.599**; @4-chosen (tau 0.31) 0.767 / 0.614; no NMS tau 0.27: 0.779 / 0.597; oracle 0.920 / 0.749 | the extra 8 epochs add ~+0.001: the recipe has converged at ~38 epochs. **Round-2 best** (by a hair) |
| E14 | E13 through the harness: `best/config.json` (= `config_r2.json`: ktip 16, NMS 5, tau 0.23) -> `run_predictor.py` -> `score.py` | `best/val_preds_r2.json`, `best/val_score_r2.json`, `best/val_score_r2_tols.json` | **F1@8 0.8017 (P 0.8477, R 0.7605), F1@4 0.6006 (P 0.635, R 0.570)**; F1 @2/3/5/6 0.249/0.463/0.683/0.735; Chamfer median 2.69 px; group-macro F1 0.736; count MAE 1.75 | beats YOLO26s-pose base (0.7993 / 0.5964) and the published decode (0.8015 / 0.585) on both; below stage 0 @8 (0.809) and stage 1 (0.820 / 0.608) |
| E15 | speed + size of E13: `code/bench.sh best/config_r2.json r2best` (interleaved with the YOLO26s-pose base, 2 reps; GPU0 lightly shared), `harness/complexity.py` | `runs/bench_r2best_{1,2}.json`, `runs/bench_yolo_base_r2best_{1,2}.json`, `runs/bench_r2best_nonms.json`, `best/complexity_r2.json` | **ours b16 207 / 206 crops/s, b32 215 / 218; YOLO base b16 86 / 83, b32 87 / 76 (2.4-2.8x)**. Batch 1: ours p50 25.4-25.7 ms (39 crops/s) vs YOLO base 13.7-14.2 ms (61-63 crops/s); no NMS batch 1 still 22.6 ms. **14.28 M params, 52.5 GFLOPs/crop** (Hydra 91 M / 259) | batch throughput goal met by a wide margin; batch-1 latency is 1.8x worse than YOLO base (kernel-launch bound: ~hundreds of small arm-head ops) |

Error anatomy of E13 at its operating point (`missed.py`, ktip 16, tau 0.23, NMS 5): 3,642 / 4,801 matched at 8 px;
1,159 missed = **low score 43%** (499; median best score of their good curves 0.16 vs tau 0.23), bad curve 35%
(172 truncated + 230 overshoot), suppressed by NMS / taken by a neighbour 13% (147), no anchor 10% (111; E8 215,
the tip proposals and longer training recover half). FPs 659 = 37 duplicates, 398 near a GT arm (8-16 px), 224 junk.
8-not-4 matches (913): base-end error median 10.2 px (62% > 8 px) vs tip 5.5 px: unchanged from E8.

## What round 2 shows

1. **Harness val F1@8 0.8017 / F1@4 0.6006** (round 1: 0.7872 / 0.5846): +0.015 / +0.016, now above YOLO26s-pose base
   and the published decode on both tolerances, with 14.3 M params and 2.4-2.8x the batched throughput of YOLO base.
   **Still below stage 1 (0.820 / 0.608) by 0.018 / 0.007**, and below stage 0 @8 (0.809).
2. Training length was worth ~+0.01; the recipe saturates by ~30-38 epochs (E13's 8 extra epochs: +0.001). It is not
   the main limit any more. Score from the final curve (E11) and seeing past the ends (E12) are both within noise.
3. The remaining gap is the same two things: ranking (43% of misses have a good curve that is scored too low; the
   duplicates are gone) and the base end (median 10 px error on 8-not-4 matches). The dense maps still trail Hydra
   after 38 epochs (support Dice 0.636 vs 0.686, tip / base peak recall 0.73 / 0.75 vs 0.83 / 0.84) and the GT-anchor
   ceiling is 0.92 / 0.75 vs stage 0 on Hydra-B features 0.95 / 0.78: the YOLO26s trunk + 96-ch stride-4 FPN is now the
   likely limit (Hydra has 91 M params; we use 9 M in the trunk).
4. Batch-1 latency was 25 ms eager vs YOLO base 14 ms (kernel-launch bound); fixed by CUDA-graph replay in the
   predictor (E16 below: 8-11 ms, faster than YOLO base at every batch size).

## Next (round 3)

1. Bigger trunk, one change: YOLO26m backbone + PAN (e012-style init from a YOLO26m-pose fit on train if one exists,
   else COCO yolo26m-pose), same E11 recipe, 30 epochs; or widen the stride-4 FPN / dense heads (c4 96 -> 160,
   hidden 64 -> 96) on YOLO26s. Both stay far below Hydra's 91 M; measure speed against the YOLO base.
2. (done in E16) batch-1 latency via CUDA graphs.
3. Ranking: score supervision for more than the one-to-one positive (e.g. rank loss among on-arm proposals, or a
   second one-to-many score head used only for training as in YOLO26/v10 dual assignment).
4. Base end: a base-specific end head (local window around the predicted base end, regress offset along the tangent),
   since the extension test (E12) did not fix it.

## Files (round 2)

`best/`: `config.json` = `config_r2.json` (E13, ktip 16, NMS 5, tau 0.23; checkpoint `r2d_ft_ctrl_ep008.pt`),
`val_preds_r2.json`, `val_score_r2.json`, `val_score_r2_tols.json`, `complexity_r2.json`; round-1 files renamed
`config_r1_e4nms7.json`, `val_preds_r1.json`, `val_score_r1.json`, `complexity_r1.json`. `code/` gains `missed.py`
(error anatomy), `net_kwargs` in `net.py` (score_final, ext options), `train.py --init/--warm/--score_final/--ext`,
`evaluate.py --taus/--nms_list` and NMS 5/10 in the sweep. Intermediate checkpoints deleted (each run keeps its final
one). `cache/` (13 GB dense targets) kept for round 3. Nothing left running. No test file opened.
GPU use in round 2: E10 2.1 h + E11 2.2 h (in parallel), E12 + E13 0.7 h each (in parallel), evals / benches ~0.5 h;
at most 2 training runs at once (24 GB) plus one 3 GB eval.

## Round 2 addendum: batch-1 latency (E16)

| # | what | output | result | decision |
|---|---|---|---|---|
| E16 | predictor option `cuda_graph` (capture the fixed-shape network + NMS once per batch size, replay; only for batches <= `graph_max_batch` 4, larger batches run eagerly) | `runs/bench_ab_config_r2{,_graph}_{1,2}.json`, `runs/bench_r2graph4_{1,2}.json` + `runs/bench_yolo_base_r2graph4_{1,2}.json` (interleaved, GPU0 at 100% from other agents' jobs) | identical val predictions (4,307 polylines, F1 0.8017 / 0.6006). Batch-1 p50 **8.4-10.9 ms** (19 ms in one contended slot) vs 25-30 ms eager; **in the same slots: ours b1 59-88 / b16 156-175 / b32 123-188 crops/s vs YOLO26s-pose base 41-45 / 48-56 / 48-49** | `best/config.json` now = `config_r2.json` + `cuda_graph: true`; ours is faster than YOLO base at every batch size |

# Round 3 (started 2026-11-21 00:57; GPU0 free of other agents' training at the start; my jobs together 24-27 GB reserved, two trainings + one 3 GB eval at most)

Goal unchanged: beat the stage-1 chain (0.8201 / 0.6080) with one network and no stage-1 post-processing. Round-2 plan was
capacity (YOLO26m trunk, or a wider stride-4 neck), ranking (score supervision beyond the one-to-one positive), base end.

## Round 3 experiments (all val; `evalvar.py` = paper matcher `hc.score`, end to end from images, NMS 5, tau swept; "monitor" = train.py's no-NMS val monitor)

| # | what (one change) | output | val (F1@8 / F1@4) | decision |
|---|---|---|---|---|
| E17 | **r3a_m_ep30**: E11 recipe on a **YOLO26m** trunk (backbone + PAN of the yolo_pose campaign's e014 = YOLO26m-pose fit on train only; `--trunk yolo_m`); 24.3 M params (trunk 19.0); stopped at ep 13 (0.75 h) to free the slot | `runs/r3a_m_ep30/{train.log,ep012.pt}` | monitor ep 6 / 12: 0.735 / 0.754 (E11 same epochs 0.750 / 0.763); loss and Chamfer behind the s trunk at every step | **stopped / rejected**: the bigger trunk learns slower and is behind at equal steps; 1.7x params for no sign of gain at this schedule |
| E18 | **r3b_wide_ep30**: E11 recipe, stride-4 neck 96 -> 160 ch and dense-head hidden 64 -> 96 (Hydra uses 256 / 128); 15.0 M params; 30 epochs, 1.75 h shared | `runs/r3b_wide_ep30/{train.log,ep030.pt,ep030_evalvar.json}` | monitor ep 6-30: 0.748 / 0.766 / 0.767 / 0.775 / 0.776 (E11 0.750 / 0.763 / 0.775 / 0.777 / 0.781). **NMS5 tau 0.23: 0.8003 / 0.5987; tau 0.25: 0.7958 / 0.6037** (E11 same sweep: 0.7990 / 0.5959; 0.7988 / 0.6048) | **rejected**: tie with E11 at +~35 GFLOPs. Neck/head width is not the limit |
| E19 | inference variants on E13 (no training): a 3rd refiner pass (last refiner reused), K 48 -> 64 anchors, NMS radius 3 / 4 / 6 | `runs/r2d_ft_ctrl/evalvar_{extra_K,nms}.json` | all within +-0.002 of E13 at every tau (e.g. extra pass tau 0.23: 0.8009 / 0.5999; K 64 tau 0.25: 0.8009 / 0.6049; NMS 4 tau 0.25: 0.7994 / 0.6069) | rejected: proposals, refinement depth and NMS are not limits |
| E20 | two-view test-time fusion on E13 (`code/evaltta.py`: crop + hflip or rot180 in one batch, curves paired across views within 4/8 px, control points and scores averaged, unpaired score x0.5 or x1) | `runs/r2d_ft_ctrl/evaltta.json` | best @8 0.7972 (rot180, pair 8, solo 0.5, tau 0.21) < single view 0.8001; @4 up to 0.613 (rot180 pair 4, tau 0.25) at @8 0.782 | rejected: misses are systematic, not view noise; and it doubles the cost |
| E21 | **r3c_ft_o2m**: E13's fine-tune (from E11 ep30, 8 ep, 0.3x lr) + a one-to-many auxiliary score head (every curve within 8 px of a GT arm: target exp(-C/4), weight 1.0) on the same token; 0.45 h | `runs/r3c_ft_o2m/{ep008.pt,evalvar_smode.json}`, harness `runs/r3c_ft_o2m/config_tau02{3,5}_preds.json` | one-to-one head: tau 0.23 0.8021 / 0.5990, tau 0.25 0.8023 / 0.6064 (E13 0.8001 / 0.5994, 0.7998 / 0.6072); the o2m head ranks worse (best 0.7828 / 0.6032), geometric mean of both 0.8021 / 0.6027. Harness tau 0.25: 0.8011 / 0.6056 (E13 0.8024 / 0.6084) | **rejected**: richer score supervision does not change the ranking |
| E22 | E13 through the harness at **tau 0.25** (val-chosen: evalvar showed tau 0.25 dominates 0.23 on the @8 + @4 sum) | `best/val_preds_r3.json`, `best/val_score_r3.json`, `best/val_score_r3_tols.json` | **F1@8 0.8024 (P 0.8731, R 0.7423), F1@4 0.6084 (P 0.6619, R 0.5628)**; F1 @2/3/5/6 0.254/0.470/0.688/0.740; Chamfer median 2.66 px; group-macro F1 0.730; count MAE 1.97 | **new best operating point** (same network): above stage 1 at 4 px (0.6080), still 0.018 below at 8 px; `best/config.json` tau 0.23 -> 0.25 (old file kept as `config_r2_graph_tau023.json`) |
| E23 | **r3e_ft_dupneg**: E13's fine-tune with the score-loss weight of unmatched curves lying within 4 px of a GT arm (near-duplicates) cut from 1 to 0.25 (tests "duplicate negatives teach the score to suppress real neighbouring arms"); 0.45 h | `runs/r3e_ft_dupneg/{ep008.pt,evalvar.json}` | NMS5 tau 0.23: 0.8020 / 0.5968; tau 0.25: 0.8023 / 0.6052; monitor without NMS drops (0.780 vs 0.781 control, more duplicates) | rejected: within noise of E13 |
| E24 | **r3f_ft_qtau8**: E13's fine-tune with a flatter score target exp(-C/8) (also in the score-aware match metric); tests "a target that cares less about precision separates real arms from junk better at 8 px"; 0.45 h | `runs/r3f_ft_qtau8/{ep008.pt,evalvar.json}` | NMS5 tau 0.32: 0.8030 / 0.5979; tau 0.34: 0.8015 / 0.6014; tau 0.40: 0.7811 / 0.6088 | rejected: same P/R frontier as E13 (scores shift up, ranking unchanged) |
| E26 | speed of the round-3 best (`code/bench.sh best/config.json r3best`, interleaved with the YOLO26s-pose base, 2 reps; GPU0 shared with my E25 training) | `runs/bench_r3best_{1,2}.json`, `runs/bench_yolo_base_r3best_{1,2}.json` | **ours b1 p50 9.3-9.5 ms (84 crops/s), b16 135 / 139, b32 139 / 147 crops/s; YOLO base same slots b1 26.8-26.9 ms (40), b16 69 / 65, b32 69 / 71** | ours 2.0-2.1x YOLO base at every batch size; 14.28 M params, 52.5 GFLOPs |
| E25 | **r3d_long_ep80** (LEFT RUNNING): E11 recipe from scratch, 80 epochs (20,240 steps) instead of 30, to measure whether a Hydra-like schedule still pays; started 02:25, ~0.8 s/step shared -> ends ~07:00 PST 2026-11-21; snapshots every 10 epochs | `runs/r3d_long_ep80/{train.log,monitor.json,ep0X0.pt}` | monitor ep 10: 0.766 / 0.579 (E11 ep 12: 0.763 / 0.585, at a higher lr) | evaluate in round 4 with `evalvar.py --nms 5 --taus 0.21,...,0.29`, then the harness |

## Round 3 diagnostics (E13; scripts `code/longmiss.py`, scratch compare scripts)

- **Recall by arm length, ours (E13 tau 0.23) vs the stage-1 chain** (paper matcher, 8 px): < 40 px 0.511 vs 0.386; 40-80
  0.667 vs 0.647; 80-120 0.804 vs 0.823; **120-160 0.829 vs 0.879; 160-200 0.840 vs 0.872**; 200+ 0.70-0.80 vs 0.75-0.92.
  No-tip arms 0.327 vs 0.225. By family the gap is in `starseg` FPs (391 vs 300) and `arm_pit` / `sleepy_stars` recall
  (0.88 vs 0.92, 0.82 vs 0.85). Only 69% of GT arms are found by both methods: the two make different errors.
- The geometry of the best curve near each long arm is as good as stage 1's (median Chamfer 2.86 vs 2.95 px at 120-160
  px, length ratio 0.976 vs 0.969, tip error 3.3 vs 3.1 px): **reach is not the problem**. A 10-control-point cubic
  B-spline fits GT arms to 0.2-0.4 px mean (1.7 px p95 at 200+ px), so the representation is not a limit either.
- **Missed long arms (>= 80 px, 641 at tau 0.23): 360 low score, 130 truncated, 111 overshoot, 26 taken by a neighbour,
  14 NMS.** For the low-score ones the best curve is good (median Chamfer 4.9 px, i.e. target exp(-4.9/4) = 0.29) but
  scored 0.135 (best on-arm score 0.18). They sit in dense arm fields (sunflower stars with many parallel arms, arms over
  other animals, near-edge-on views) — see `runs/r2d_ft_ctrl/longmiss.png`. The score under-rates real arms in
  crowded fields; neither a one-to-many score (E21), softer duplicate negatives (E23) nor a flatter target (E24) changes
  that ranking.
- E22 error anatomy (tau 0.25, NMS 5, `runs/r2d_ft_ctrl/missed_tau025_nms5_ktip16.json`): 3,550 / 4,801 matched;
  missed: low score 600 (48%), overshoot 230, truncated 172, suppressed/taken 137, no anchor 112. FPs 526 = 22
  duplicates (0.54 per 100 predictions), 319 near a GT arm, 185 junk. No-tip recall 0.297. Base end unchanged (8-not-4
  matches: base error median 10.1 px vs tip 5.4 px).

## What round 3 shows

1. **Best val (harness, no post-processing): F1@8 0.8024 / F1@4 0.6084** (E13 at tau 0.25; round 2 0.8017 / 0.6006).
   @4 now matches stage 1 (0.6080); @8 is still 0.018 short (0.820). Same 14.28 M-parameter network.
2. Every model change this round was null at the operating point: bigger trunk (E17), wider neck/heads (E18), extra
   refinement / more proposals / NMS radius (E19), two-view TTA (E20), one-to-many score (E21), soft duplicate negatives
   (E23), flatter score target (E24). With E12/E13 in round 2 that is seven one-change tests within +-0.003 of
   0.800 / 0.600: the recipe sits on a plateau. The round-2 reading (trunk capacity is the limit) is not supported.
3. What separates us from stage 1 is recall on long arms with visible tips in crowded fields (-3 to -5 points), where a
   good curve exists but is scored low. Stage 1 gets these from a GRU tracer over Hydra-B features plus a learned
   rescorer on hand-built lens features; our score sees only features sampled along the curve plus cross-arm attention.

## Next (round 4)

1. Evaluate E25 (80 epochs). If it gains, it is the last cheap lever.
2. Score inputs, one change: give the score block explicit evidence a rescorer uses (mean / min of support,
   centreline and embedding consistency along the curve, tip heat at the end, base heat at the start, distance of the
   curve to its nearest kept neighbour) as extra token inputs, so crowded-field arms are not judged from pooled features
   alone. This is a learned part of the network, not post-processing.
3. If neither moves 8 px, report the plateau: 0.802 / 0.608 with 14 M params at 2-3x YOLO26s-pose throughput.

## Files (round 3)

`code/`: `net.py` (`--trunk yolo_m`, optional o2m score head + `FusedNet.score_mode`), `train.py` (`--aux_o2m`,
`--dup_negw/--dup_c`), `predictor.py` (`score_mode` option), new `evalvar.py` (inference-variant / tau x NMS sweep with
the paper matcher), `evaltta.py` (two-view fusion), `longmiss.py` (long-arm miss anatomy + montage). `best/`:
`config.json` (E13 checkpoint, tau 0.25, NMS 5, ktip 16, cuda_graph), `config_r2_graph_tau023.json` (round-2 setting),
`val_preds_r3.json`, `val_score_r3.json`, `val_score_r3_tols.json`. Runs keep only their final checkpoint
(r3a keeps ep012). `cache/` (13 GB dense targets) kept for round 4 and E25. No test file opened.
GPU use in round 3: E17 0.75 h + E18 1.75 h, E21 / E23 / E24 0.45 h each, E25 running (started 02:25), evals and
benches ~0.6 h; at most two trainings at once (24-27 GB reserved incl. expandable segments) plus one 3 GB eval.

# Round 4 (started 2026-11-21 03:40 PST; GPU0 shared with E25 (mine, until 06:05) and other users' small processes; at most two of my trainings at once, <= 24 GB)

Goal unchanged: beat the stage-1 chain (0.8201 / 0.6080) with one network and no stage-1 post-processing. Round-3 plan:
evaluate the 80-epoch run (E25), give the score explicit rescorer-style evidence, otherwise report the plateau.
All rows: val only, `evalvar.py` (paper matcher `hc.score`, end to end from images) unless "harness"; "monitor" = train.py's
no-NMS approximate monitor. Fine-tunes are the E13 recipe (from E11 ep30, 8 epochs, lr 1.2e-4 / bb 6e-5, warm-up 100,
~25 min each on the shared GPU); their control is E13 (monitor ep 8 0.7814 / 0.5995; evalvar NMS5 tau 0.25 0.7998 / 0.6072,
tau 0.23 0.8001 / 0.5994).

## Round 4 experiments

| # | what (one change) | output | val (F1@8 / F1@4) | decision |
|---|---|---|---|---|
| D1 | diagnostic: E13 on 1,000 train crops (no aug) vs val, no NMS (`scratch/trainval_gap.py`) | results.jsonl | train 0.851 / 0.731 vs val 0.781 / 0.611; best score of an arm's good (<= 6 px) curve: median 0.52 train vs 0.45 val, < 0.25 for 11% vs 15% | a 0.07 generalisation gap at 8 px, spread over geometry and score (not a score-only overfit) |
| E27 | weight soups of the round-2/3 fine-tunes (E13 + E21 + E23 [+ E24]; `code/soup.py`) | `runs/soup/s{3,4}_*_evalvar.json` | NMS5 tau 0.25: 0.8022 / 0.6034 and 0.8042 / 0.5967 | rejected: same-start fine-tunes average to the same model |
| E28 | **r4a_ft_evid**: + residual score branch (zero-init last layer, 5x lr) on 30 rescorer-style evidence features of the final curve, read from the activated maps: support / centreline mean, min, p10; Hydra direction vs curve tangent; progress at the ends and its correlation with arc length; base / tip heat at both ends; embedding spread along the curve; length, border distance; Chamfer / embedding distance / length ratio to the nearest other proposal, proposals within 4/8/16 px; crop anchor-peak count (`net.evidence`, +0.04 M params) | `runs/r4a_ft_evid/{ep008.pt,evalvar.json}` | monitor 0.7842 / 0.6034; NMS5 tau 0.25 **0.8018 / 0.6059**; tau 0.29 0.7847 / 0.6138 | rejected: the round-3 plan's main test is null — the score already has this information (or the maps cannot separate these arms) |
| E29 | **r4b_ft_in736**: YOLO trunk input 640 -> 736 (finer stride-4 maps for crowded parallel arms) | `runs/r4b_ft_in736/` | monitor 0.7666 / 0.5936 (control 0.7814) | rejected: an 8-epoch fine-tune does not adapt to the scale change; a from-scratch run at 736 was not affordable this round |
| E30 | decode diagnostic on E13: crop-relative threshold (keep s >= tau, or s >= lo and s >= r x crop max) — tests "blurry crops score every arm low" | `scratch/relthr.py` | best 0.800 / 0.598 vs global tau 0.8016 / 0.6062 | rejected: missed arms are not explained by crop-wide low scores |
| E31 | **r4c_ft_sact**: E28 but the score block (sref + score MLP, re-initialised, 5x lr) reads only the 19 activated maps, no trunk features (tests "the score overfits through trunk features") | `runs/r4c_ft_sact/` | monitor 0.7748 / 0.5832; NMS5 tau 0.23-0.25 0.789 / 0.586 | rejected (-0.013): the trunk features carry score information the maps lack |
| E32 | **r4d_ft_geob**: geometry loss on the network's own on-arm proposals weight 0.5 -> 1.5 (tests "bad curves come from under-weighted set-B geometry") | `runs/r4d_ft_geob/` | monitor 0.7815 / 0.5978; NMS5 tau 0.25 0.8008 / 0.6035 | rejected: within noise |
| E33 | **r4e_ft_scorew4**: score loss weight 1 -> 4 (tests "shared features get too little score gradient") | `runs/r4e_ft_scorew4/` | monitor 0.7844 / 0.6003; NMS5 tau 0.25 0.8033 / 0.6045 | rejected: within noise |
| E25 | **r3d_long_ep80** (round-3 launch, finished 06:05; 3.7 h shared): E11 recipe from scratch for 80 epochs | `runs/r3d_long_ep80/{ep060,ep070,ep080}.pt, *_evalvar.json` | monitor ep 40-80: 0.781 / 0.780 / 0.788 / 0.793 / 0.789 (best no-NMS monitor of the campaign); ep 80 NMS5 tau 0.25 0.7981 / 0.6089, tau 0.29 0.7879 / 0.6162; ep 70 tau 0.29 0.7900 / 0.6194 | longer training raises 4 px (+0.008 at the @4-chosen tau) and removes duplicates, but 8 px stays at 0.80 |
| E34 | **cross-run weight soup**: uniform average of E13 and E25 ep80 (two trajectories from the same seed-20261120 init; `soup.py`). Other soups: + E33 + E28 (tau 0.25 0.8049 / 0.6086), + E25 ep70 (0.8029 / 0.6073) | `runs/soup/e13_e25.pt` = `best/soup_e13_e25.pt`, `runs/soup/*evalvar*.json` | evalvar NMS6 tau 0.26 0.8034 / 0.6110, tau 0.27 0.8029 / 0.6142. **Harness, tau 0.27, NMS 6: F1@8 0.8021 (P 0.871, R 0.743), F1@4 0.6150 (P 0.668, R 0.570)**; @2/3/5/6 0.260 / 0.471 / 0.695 / 0.748; Chamfer median 2.63 px; tau 0.25: 0.8029 / 0.6073; tau 0.26: 0.8016 / 0.6126 | **new best operating point**: ties E22 at 8 px (0.8021 vs 0.8024) and +0.0066 at 4 px (better at 2-6 px); same 14.28 M network, so speed is unchanged. `best/config.json` now points to it (E22 kept as `best/config_r3_e22.json`) |
| E36 | speed of the round-4 best (`code/bench.sh best/config.json r4best`, interleaved with the YOLO26s-pose base, 2 reps; no own training running) | `runs/bench_r4best_{1,2}.json`, `runs/bench_yolo_base_r4best_{1,2}.json` | **ours b1 p50 7.5 ms (133 crops/s), b16 208 / 208, b32 215 / 220 crops/s; YOLO base b1 13.3-13.5 ms (64), b16 85 / 86, b32 86 / 86** | ours 2.1-2.6x YOLO base at every batch size |
| E35 | **r4f_ft_e25**: the E13 fine-tune applied to E25 ep80 (seed 20261121; 13 min alone) | `runs/r4f_ft_e25/{ep008.pt,ep008_evalvar.json}` | monitor 0.7908 / 0.6204; NMS6 tau 0.25 0.8003 / 0.6037; NMS5 tau 0.29 0.7892 / 0.6121 | alone on the plateau; soup ingredient |
| E37 | **soup of E13 and E35** (`soup.py`), tau 0.27, NMS 6 | `best/soup_e13_e35.pt`, `best/config.json`, `best/val_preds_r4.json`, `best/val_score_r4{,_tols}.json`, `best/missed_r4.json` | evalvar NMS6 tau 0.26 0.8070 / 0.6100, tau 0.27 0.8055 / 0.6136. **Harness (best/config.json): F1@8 0.8065 (P 0.876, R 0.747), F1@4 0.6152 (P 0.668, R 0.570)**; @2/3/5/6 0.262 / 0.473 / 0.699 / 0.750; Chamfer median 2.64 px; group-macro F1 0.733; count MAE 1.92 | **round-4 best**: above E22 (0.8024 / 0.6084) and E34 at both tolerances; beats stage 1 at 4 px (0.608), 0.0136 short at 8 px (0.820) |
| E38/39 | two more seed fine-tunes (E25 ep80 and E11 ep30, seed 20261122) to test larger soups: E13+E35+E38, E13+E39+E35+E38 | `runs/r4g_ft_e25_s2/`, `runs/r4h_ft_e11_s2/`, `runs/soup/*_evalvar.json` | NMS6 tau 0.26: 0.8039 / 0.6129 and 0.8035 / 0.6109 | not better than E37: the soup gain is real but small (~+0.002-0.004 @8, +0.005-0.008 @4) and E37 sits at its lucky end; expect ~0.804 / 0.613 from a fresh soup |

Error anatomy of E37 (`missed.py`, tau 0.27, NMS 6, ktip 16): 3,589 / 4,801 arms matched at 8 px; 1,212 missed = low score 574 (47%;
best good-curve score quartiles 0.14 / 0.19 / 0.24), overshoot 224, truncated 172, suppressed / taken 134, no anchor 108. FPs 520 = 27
duplicates (0.66 per 100 predictions), 312 near a GT arm, 181 junk. No-tip-arm recall 0.285. 8-not-4 matches: base-end error median
10.1 px vs tip 5.4 px (unchanged since round 1).

## What round 4 shows

1. **Best val (harness, no post-processing): F1@8 0.8065 / F1@4 0.6152** (E37; round 3 0.8024 / 0.6084): +0.004 / +0.007. The 4-px goal
   is met (stage 1 0.6080); at 8 px the network is still 0.0136 below stage 1 (0.8201) and 0.0025 below stage 0 (0.809).
   It is above the YOLO26s-pose base (0.7993 / 0.5964) and the published decode (0.8015 / 0.585) at both tolerances.
   Same 14.28 M-parameter, 52.5 GFLOP network (Hydra 91 M / 259): 7.5 ms at batch 1 and 208-220 crops/s at batch 16-32,
   2.1-2.6x the YOLO26s-pose base in the same slots.
2. The only gain came from **weight averaging** of runs that share an initialisation (E34, E37). Every one-change model test was null
   again: explicit rescorer evidence for the score (E28), an act-only score block (E31, worse), finer input (E29, worse as a fine-tune),
   set-B geometry weight (E32), score-loss weight (E33), crop-relative threshold (E30). With rounds 2-3 that is 13 one-change tests
   within +-0.003 of 0.800 at 8 px.
3. **80 epochs (E25)** gives the best no-NMS monitor of the campaign (0.793 / 0.621 at ep 70) and +0.008 at the 4-px-chosen tau, but
   at 8 px with NMS it stays at 0.80: training length is not what holds back 8 px.
4. D1: the network fits train far better than val (no-NMS 0.851 vs 0.781 at 8 px) and the shortfall is spread over geometry and score.
   The missed arms are the same as in round 3 (crowded parallel arms, low-contrast IR crops, arms over other animals); stage 1 gets
   more of them from Hydra-B's 91 M-parameter, 194-epoch dense maps plus the GRU tracer. Within this round's budget no change to the
   score, inputs, losses or decoding moved 8 px by more than the soup's +0.004.

## Status and what would be next

Plateau at 8 px: rounds 3 and 4 together moved 8 px by +0.0007 (E22) and +0.004 (E37), the latter from weight averaging only.
4 px goal met; speed and size goals met with a wide margin. Not tried (too long for this round): training from scratch at a larger input
(736-768) or with a larger trunk for the full 80-epoch schedule (E17/E29 were only fine-tunes or truncated runs), feature distillation
from Hydra-B during training (a training-only teacher, still one network at inference), and multi-seed soups from scratch.

## Files (round 4)

`code/`: `net.py` (`evidence()` + optional residual evidence score branch `evid`, `score_act`, `insize` via `net_kwargs`),
`train.py` (`--evid --evs_lr --score_act --insize --geoB_w --score_w`; `--init` now skips shape-mismatched keys), new `soup.py`
(uniform weight soup), `dumpcands.py` (val candidate dump), `tols.py` (paper matcher at 2-8 px on a harness predictions file);
`evalvar.py` uses the arm head's own score path (`score_of`). `scratch/`: `trainval_gap.py` (D1), `relthr.py` (E30), `t_evid.py`.
`best/`: `config.json` (E37: `soup_e13_e35.pt`, tau 0.27, NMS 6, ktip 16, cuda_graph), `config_r4_e34.json` (`soup_e13_e25.pt`),
`config_r3_e22.json` (round-3 best, `r2d_ft_ctrl_ep008.pt`), `val_preds_r4.json`, `val_score_r4.json`, `val_score_r4_tols.json`,
`missed_r4.json`. Runs keep only final checkpoints (`runs/r4*/ep008.pt`, `runs/r3d_long_ep80/ep080.pt`); soup checkpoints other than
the two in `best/` are deleted (rebuild with `soup.py`). **`cache/` (13 GB dense targets) deleted at campaign end** — rebuild it before any
further training with `code/targets.py --split train` (and `--split val`), which runs Hydra's rasterizer on the split shapes. Nothing left running. No test file opened.
GPU use in round 4: E25 tail ~2 h, eight 8-epoch fine-tunes ~0.2-0.45 h each (at most two at once, <= 24 GB incl. E25), evals and
the bench ~0.5 h.
