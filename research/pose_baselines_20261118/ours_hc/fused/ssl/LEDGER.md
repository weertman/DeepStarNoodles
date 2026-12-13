# Fused network, SSL-trunk hybrid: ledger (round 1 started 2026-11-21 11:26 PST)

Hypothesis (user's): self-supervised (DINOv3) trunks learn better dense fields (data); YOLO has the better internal
structure (neck / heads). Test: a HYBRID = DINOv3 ConvNeXt trunk + the YOLO26s PAN neck + the stage-1 fused heads, trained
with SSL-appropriate settings, then a size sweep (Tiny / Small / Base) for a speed-accuracy curve.

Rules: single checkpoints only (no soups, ensembles, TTA); train on train (4,062 crops), select on val (478 crops); no
test file opened. GPU1 only (shared with another user's ocean-mind job holding 17 GB), CPU taskset -c 32-47, <= 30 GB.

References (val, harness): **E22 (stage 1 best single checkpoint, YOLO26s trunk) 0.8024 / 0.6084** (F1@8 / F1@4), 14.3 M
params, 52.5 GFLOPs, 133-222 crops/s (A6000); stage-1 chain (published Hydra + tracer + learned decoding) 0.8201 / 0.608;
YOLO26s-pose base 0.7993 / 0.5964. Stage 0 (head on the frozen Hydra = DINOv3 ConvNeXt-B fine-tuned 194 epochs) had a
GT-anchor ceiling 0.95 / 0.78 vs 0.92 / 0.75 for the YOLO26s fused net; Hydra's maps: support Dice 0.686 vs 0.636,
tip / base peak recall 0.83 / 0.84 vs 0.73 / 0.75. A plain DINOv3 ConvNeXt-T trunk lost in stage-1 round 1 (E3: 0.746 vs
0.786 at 12 epochs, LiteFPN directly on the ConvNeXt stages, no YOLO neck).

## Build (round 1)

- `code/` = copy of `stage1/code` (original untouched); `predictor.py` / `bench.sh` point here, bench on GPU1, CPUs 32-47.
- `cache/`: hard links to `stage2/cache/train_dense_u8.npy` / `train_inst_i8.npy` (built today by the identical
  `targets.py`; a hard link shares the page cache and survives the other track deleting its copy).
- `code/net.py` `HybridTrunk` (`--trunk hyb_t | hyb_s | hyb_b`): DINOv3 ConvNeXt stages 0-3 (strides 4 / 8 / 16 / 32, input
  the 512 crop at native size, ImageNet normalisation) -> 1x1 Conv-BN-SiLU adapters to the YOLO26s backbone widths
  (128 @ s4, 256 @ s8, 256 @ s16, 512 @ s32) -> YOLO26s SPPF + C2PSA + PAN (layers 9-22 of the e012 YOLO26s-pose model, fit on
  train only, weights kept). It returns exactly what the YOLO trunk returns (s4 features + PAN P3 / P4 / P5), so the LiteFPN
  (stride 4-32), the dense heads and the arm head are those of E11 / E22: **the hybrid = E11 with YOLO layers 0-8 replaced by a
  DINOv3 ConvNeXt**. Differences besides the trunk: input 512 instead of 640 (stride-4 maps 128 instead of 160 cells; Hydra
  also runs at 512).
  Init `--trunk_init lvd` (Meta's LVD-1689M SSL weights; T / S from the torch hub cache, B from `MODELS/dinov3`, all
  local, no download needed) or `hydra` (the published Hydra's DINOv3 ConvNeXt-B backbone, `MODELS/hydra.pt`, fit on
  train with val selection; strict key check passes).
  Sizes: hyb_t 38.4 M params (ConvNeXt-T 27.8 M), hyb_s 60.0 M (49.5 M), hyb_b 98.3 M (87.6 M).
- `code/train.py`: `--trunk_init --dinsize --drop_path --lr_neck --grad_ckpt` (activation checkpointing of DINO stages 1-2:
  memory only, same math; Base peak 18.5 -> 13.8 GB). Param groups: DINO stages with layer-wise decay 0.8 per stage from
  `--lr_bb`, adapters at the head lr, YOLO neck at `--lr_neck`.
- SSL recipe (`code/launch.sh`): E11 recipe (score from the final curve, score-aware one-to-one matching, qtau 4, ktip 16,
  Hydra's losses / augmentation, EMA 0.999, batch 16, AdamW wd 0.01, cosine to 3%) with head lr 4e-4, **DINO lr 6e-5
  (0.15x head) with stage decay 0.8** (stage 0 / stem 3.1e-5), YOLO neck 2e-4 (E11's trunk lr), adapters 4e-4, **1000-step
  warm-up**, **drop path 0.1**, **40 epochs** (10,120 steps; E11 30, E22 = E11 + 8 fine-tune epochs).
- Smoke tests (scratch, deleted): hyb_b 60 steps on 1,600 crops, 1.2 s/step on an idle GPU1, 18.5 GB peak (13.8 GB with
  `--grad_ckpt 1`, same speed); dense fwd + bwd at batch 16: T 0.39 s, S 0.62 s, B 0.67 s.

## Experiments

| # | what (one change) | output | val (F1@8 / F1@4) | decision |
|---|---|---|---|---|
| H1 | **h1_t_lvd_ep40**: hybrid ConvNeXt-T (LVD) + YOLO26s PAN, SSL recipe, 40 epochs; 11:35-15:49 (4.1 h, GPU1 shared with H2 and another user's job at 100%, 1.4-1.6 s/step) | `runs/h1_t_lvd_ep40/{train.log,monitor.json,ep040*.json,eval_ep040.json}` | monitor ep 8/16/24/32/40: 0.696 / 0.728 / 0.747 / 0.758 / 0.766 (E11 ep 6-30: 0.750 / 0.763 / 0.775 / 0.777 / 0.781). evalvar: NMS6 tau 0.23 0.7874 / 0.5809; NMS5 tau 0.25 0.7816 / 0.5870 (sum-chosen). **Harness (NMS5, tau 0.25): F1@8 0.7828 (P 0.879, R 0.706), F1@4 0.5862**; @2/3/5/6 0.242 / 0.461 / 0.670 / 0.721; Chamfer median 2.62 px; group-macro 0.698. Oracle GT anchors 0.932 / 0.708. Dense: support Dice 0.638, tip / base recall6 0.738 / 0.746 (Hydra 0.686 / 0.832 / 0.842; YOLO-trunk E10 0.636 / 0.734 / 0.750) | **rejected**: -0.020 / -0.022 vs E22 with 2.7x params; the dense maps are no better than the YOLO26s trunk's |
| H2 | **h2_b_lvd_ep40**: hybrid ConvNeXt-B (LVD), same recipe, `--grad_ckpt 1`; 11:36-16:30 (4.9 h, 1.8-1.9 s/step) | `runs/h2_b_lvd_ep40/{...}`, `best/` | monitor ep 8/16/24/32/40: 0.725 / 0.757 / 0.776 / 0.782 / 0.784 (@4-best 0.524 / 0.570 / 0.595 / 0.615 / 0.619; E22's own fine-tune monitor 0.781 / 0.611). evalvar: NMS6 tau 0.23 **0.8058 / 0.6034** (best @8); NMS6 tau 0.27 0.8026 / 0.6158 (best sum). **Harness (NMS6, tau 0.27): F1@8 0.8021 (P 0.887, R 0.732), F1@4 0.6178 (P 0.684, R 0.564)**; @2/3/5/6 0.255 / 0.482 / 0.693 / 0.746 (E22 0.254 / 0.470 / 0.688 / 0.740); Chamfer median 2.59 px (E22 2.66). Harness at the @8-chosen point (NMS6, tau 0.23): **0.8055 / 0.6059**. Oracle 0.934 / 0.726 (E13 0.920 / 0.749). Dense: Dice 0.652, tip / base recall6 0.758 / 0.764, embedding acc 0.901 | **new best single checkpoint by the @8 + @4 sum** (1.4199 vs E22 1.4108): ties E22 at 8 px (-0.0003; +0.003 at the @8-chosen tau) and +0.0094 at 4 px; better at every tolerance 2-6 px. Gains are small (stage-1 seed noise ~+-0.003 at 8 px) for 6.9x params / 3.6x GFLOPs. `best/` = H2 |
| H3 | **h3_b_hydra_ep40** (LEFT RUNNING): H2 with the published Hydra's ConvNeXt-B backbone as init (`--trunk_init hydra`); started 15:49, 1.8-2.0 s/step -> ends ~21:00-21:30 | `runs/h3_b_hydra_ep40/` | monitor ep 8: **0.757 / 0.578** (H2 ep 8: 0.725 / 0.524; E11 ep 6 0.750 / 0.573) | evaluated automatically by `code/chain3.sh` when it ends (evalvar + harness + evaluate.py) |
| H4 | **h4_s_lvd_ep40** (LEFT RUNNING): hybrid ConvNeXt-S (LVD), H1/H2 recipe, `--grad_ckpt 1`; started 16:42, ~2 s/step -> ends ~22:00-22:30 | `runs/h4_s_lvd_ep40/` | — | the sweep's middle point; evaluated by `code/chain3.sh` |
| H5 | speed + size (harness): `complexity.py` (CPU FLOP count, cuda_graph off, dummy weights for S / B); `run_predictor.py --bench` 160 val crops, batch 1 / 16 / 32, 2 reps interleaved with E22's predictor, GPU1 shared with H3 + another user's job at 100% | `scratch/cx_*_out.json`, `runs/bench_{e22,h1_t_lvd_ep40,h2_b_lvd_ep40}_{1,2}.json` | **params / GFLOPs: T 38.9 M / 76, S 60.5 M / 120, B 98.8 M / 191** (E22 14.3 M / 52.5; Hydra 91 M / 259). crops/s b1 / b16 / b32 (rep 1, rep 2): **E22 51-55 / 97-127 / 84-86; T 50-54 / 77-95 / 75-79; B 30 / 52-68 / 52-68**; batch-1 p50 E22 19 ms, T 22.5 ms, B 32.5 ms | B runs at ~0.55x E22's batched throughput (contended numbers; E22 alone on GPU0 earlier: 208-220 crops/s) |

## Speed-accuracy so far (val harness, sum-chosen operating point; `sweep.json`)

| trunk | params | GFLOPs | F1@8 | F1@4 | b16 crops/s (contended) |
|---|---|---|---|---|---|
| YOLO26s (E22, stage 1) | 14.3 M | 52.5 | 0.8024 | 0.6084 | 97-127 |
| hybrid ConvNeXt-T (H1) | 38.9 M | 76 | 0.7828 | 0.5862 | 77-95 |
| hybrid ConvNeXt-S (H4) | 60.5 M | 120 | running | running | — |
| hybrid ConvNeXt-B (H2) | 98.8 M | 191 | 0.8021 (0.8055 at the @8 tau) | 0.6178 (0.6059) | 52-68 |

## What round 1 shows

1. **The hybrid works and scales with trunk size**: T -> B gains +0.019 / +0.032 (harness), +0.018 monitor at every epoch from
   ep 16 on. B (LVD SSL init) reaches E22 at 8 px and passes it at 2-6 px (+0.009 at 4 px) in a single 40-epoch run, with no
   fine-tune; E22 needed 30 + 8 epochs from a trunk that had already been trained on this task (e012).
2. **The user's dense-field hypothesis is only weakly supported at this schedule**: generic SSL features (LVD) do not give
   Hydra-like maps in 40 epochs. Support Dice / tip / base recall: T 0.638 / 0.738 / 0.746, B 0.652 / 0.758 / 0.764, YOLO26s
   trunk 0.636 / 0.734 / 0.750, published Hydra (ConvNeXt-B, 194 epochs = 98k steps at batch 8, backbone lr 1e-5) 0.686 /
   0.832 / 0.842. So most of Hydra's dense advantage is its long task training, not the SSL init alone; a Tiny SSL trunk is
   no better than YOLO26s at equal epochs and loses at the curve level. Oracle-anchor @8 is higher for both hybrids (0.932 /
   0.934 vs E13 0.920) but @4 lower (0.708 / 0.726 vs 0.749): the 512-px input (stride-4 = 4 px cells vs 3.2 px at 640) is a
   likely cost at 4 px.
3. Early H3 numbers (Hydra-backbone init: monitor ep 8 0.757 / 0.578 vs 0.725 / 0.524 for LVD) say task-adapted SSL features
   transfer: this is the strongest test of "SSL data + YOLO structure" and finishes ~21:00-21:30.
4. Cost: B is 6.9x the params and 3.6x the FLOPs of E22 for a tie at 8 px; at batch 16 it runs at ~0.55x E22's throughput in
   the same contended slots. "Leaving perf on the table with a small backbone": a bigger SSL trunk buys ~+0.01 at 4 px and
   nothing certain at 8 px so far.

## Next (round 2)

1. Read H3 / H4 results (`runs/chain3.log`; evalvar + harness + dense). Fill `sweep.json`.
2. If H3 > H2: Hydra-init is the best "SSL + YOLO structure" point; try it at 640 input (`--dinsize 640`, one change) to test
   the 4-px resolution reading, and/or 60-80 epochs (SSL trunks are still rising at ep 40: B monitor +0.002 from ep 32).
3. Hybrid-T at 640 input (cheap, ~same FLOPs as E22 x1.5) to see if resolution, not features, is what T lacks at 4 px.

## Files (round 1)

`code/`: copy of stage-1 code + `HybridTrunk` (`net.py`), hybrid args (`train.py`), `launch.sh` (SSL recipe), `evalrun.sh`
(evalvar sweep -> harness -> tols at the sum-chosen point), `chain1.sh` / `chain2.sh` (eval + next launch), `chain3.sh`
(running: evaluates H3, H4 when they end). `best/`: `predictor.py` (wrapper of `code/predictor.py`), `config.json` (H2, NMS 6,
tau 0.27, ktip 16, cuda_graph), `config_by_f1_8.json` (tau 0.23), `h2_b_lvd_ep040.pt`, `val_preds*.json`, `val_score*.json`.
`sweep.json`: one row per trunk size (+ E22 reference, + Hydra-init B). `results.jsonl`: one row per evaluated run. `cache/`:
hard links to the stage-2 dense-target cache + val cache (`targets.py --split val`); delete at campaign end. Runs keep
ep008-ep040 snapshots (last.pt deleted). GPU use in round 1: H1 4.1 h + H2 4.9 h (in parallel), H3 / H4 running, evals +
benches ~0.5 h; at most two trainings at once (28.4 GB incl. allocator reserve) + one 3 GB eval between trainings.
No test file opened. Nothing outside `ours_hc/fused/ssl` edited.

## Round 2 (started 2026-11-21 16:47 PST)

State at start: H3 (Base, Hydra-backbone init) at step 2250 / 10120, H4 (Small, LVD) at step 150; GPU1 44.9 GB used
(H3 15.2 + H4 12.8 + another user's job 16.9), so no third training fits until H3 ends.
- `code/net.py` / `train.py`: `--grad_ckpt 2` = activation checkpointing of all four DINO stages (1 = stages 1-2 as
  before; memory only, same math, RNG state preserved for drop path). Old checkpoints / evals unaffected.
- GFLOPs at 640 input (harness `complexity.py`, CPU, cuda_graph off): hybrid T 116.4, B 295.0 (512: 76.3 / 190.5).
- `code/chain4.sh` (stopped): launched H7 at 21:17 when H3 had been evaluated (Hydra init won); H7 OOMed at step 0 (47 skipped
  batches) and the memory guard killed it at 48.5 GB. Cause: `checkpoint_sequential` leaves its last segment un-checkpointed,
  so the 3-block stages 0 and 3 were not checkpointed at all. Fix: `--grad_ckpt 2` now checkpoints every block of every stage
  (same math). Smoke (50 steps, 960 crops, scratch, deleted): Base at 640 13.8 GB max allocated (~15.3 GB reserved), 2.7 s/step
  next to H4. Killed run kept in `scratch/h7_killed_oom`.
- `code/chain5.sh` (running, `runs/chain5.log`): launched H6 when chain3 had evaluated H4; evaluates H6, then H7, when they
  end (evalrun.sh + evaluate.py). `code/bench2.sh`: round-2 speed bench (E22, H4, H3 interleaved).
- Lesson: with two trainings (28 GB) running, a 3 GB bench filled GPU1 (E22's batch-32 bench OOMed; nothing else hurt, the
  other user's job kept running). Run no evals or benches beside two trainings; chain5's evals run with one training left.

| # | what (one change) | output | val (F1@8 / F1@4) | decision |
|---|---|---|---|---|
| H3 | **h3_b_hydra_ep40** (from round 1): H2 with the published Hydra's ConvNeXt-B backbone as init; 15:49-21:13 (5.4 h) | `runs/h3_b_hydra_ep40/`, `best/` | monitor ep 8/16/24/32/40: 0.757 / 0.788 / 0.792 / 0.802 / 0.803 (@4 0.578 / 0.612 / 0.618 / 0.624 / 0.622; H2 0.725 / 0.757 / 0.776 / 0.782 / 0.784). evalvar: NMS5 tau 0.24 **0.8204 / 0.6076** (best @8); NMS5 tau 0.29 0.8165 / 0.6191 (best sum). **Harness (NMS5, tau 0.29): F1@8 0.8163 (P 0.883, R 0.759), F1@4 0.6192**; @2/3/5/6 0.267 / 0.488 / 0.705 / 0.759; Chamfer median 2.59 px; group-macro 0.753. **Harness at the @8-chosen point (NMS5, tau 0.24): 0.8199 / 0.6075** (stage-1 chain 0.8201 / 0.608). Oracle 0.933 / 0.733. Dense: Dice 0.666, tip / base recall6 0.783 / 0.776, embedding 0.904 | **new best single checkpoint** (sum 1.4355 vs H2 1.4199, E22 1.4108): +0.014 / +0.011 over E22 at the sum point; at the @8 point it equals the stage-1 two-model chain (0.8199 vs 0.8201) in one pass. `best/` = H3 |
| H4 | **h4_s_lvd_ep40** (from round 1): hybrid ConvNeXt-S (LVD), H1 / H2 recipe; 16:42-21:36 (4.9 h) | `runs/h4_s_lvd_ep40/` | monitor ep 8/16/24/32/40: 0.741 / 0.771 / 0.786 / 0.795 / 0.802 (@4 0.560 / 0.595 / 0.612 / 0.621 / 0.623; H2 Base LVD 0.725 / 0.757 / 0.776 / 0.782 / 0.784). evalvar: NMS6 tau 0.24 0.8201 / 0.6124 (best @8); NMS6 tau 0.25 0.8191 / 0.6142 (best sum). **Harness (NMS6, tau 0.25): F1@8 0.8182 (P 0.888, R 0.759), F1@4 0.6145**; @2/3/5/6 0.264 / 0.470 / 0.702 / 0.755; Chamfer median 2.65 px; group-macro 0.755. At the @8 point (tau 0.24): 0.8197 / 0.6128. **Oracle 0.942 / 0.772** (highest of all fused nets; E13 0.920 / 0.749). Dense: Dice 0.657, tip / base 0.765 / 0.772 | **Small beats Base with the same LVD init** (+0.016 at 8 px, -0.003 at 4 px vs H2) and ties H3 (sum 1.4327 vs 1.4355; within noise) at 0.63x the GFLOPs. Best speed-accuracy point of the hybrids |
| H5b | round-2 speed bench (`bench2.sh`), 160 val crops, 2 reps interleaved, GPU1 shared with H6 + H7 trainings and another user's job (heavier contention than round 1) | `runs/bench_r2_*` | crops/s b1 / b16 / b32 (rep 1, rep 2): **E22 45 / 74-100 / OOM; H4 (S) 31 / 51-61 / 58-60; H3 (B) 26-30 / 41-45 / 39-48**; batch-1 p50: E22 20-22 ms, S 29 ms, B 33-36 ms | S runs ~0.6x E22's batched throughput, B ~0.45x |
| H7 | **h7_b_hydra_640** (LEFT RUNNING): H3 with input 640 instead of 512 (`--dinsize 640`, `--grad_ckpt 2`); tests whether the 512 input's 4 px stride-4 cells cost F1@4 (all hybrids trail E13's oracle @4 except S). 295 GFLOPs. Relaunched 21:33, 2.1-2.9 s/step -> ends ~03:30-05:00 | `runs/h7_b_hydra_640/` | monitor ep 8: 0.744 / 0.576 (H3 at 512: 0.757 / 0.578); no early gain from 640 | chain5 evaluates it |
| H6 | **h6_t_lvd_640** (LEFT RUNNING): H1 with input 640 (one change); 116 GFLOPs = the same compute as S at 512, so H6 vs H4 is resolution vs width at equal FLOPs. Started 21:42, 2-2.9 s/step -> ends ~03:30-05:00 | `runs/h6_t_lvd_640/` | monitor ep 8: 0.684 / 0.502 (H1 at 512: 0.696 / 0.498) | chain5 evaluates it |

## Speed-accuracy after round 2 (val harness, sum-chosen operating point; `sweep.json`)

| trunk | params | GFLOPs | F1@8 | F1@4 | F1@8 / @4 at the @8-chosen tau | b16 crops/s (round 2 bench) |
|---|---|---|---|---|---|---|
| YOLO26s (E22, stage 1) | 14.3 M | 52.5 | 0.8024 | 0.6084 | — | 74-100 |
| hybrid T, LVD (H1) | 38.9 M | 76 | 0.7828 | 0.5862 | — | (round 1: 0.75x E22) |
| hybrid S, LVD (H4) | 60.5 M | 120 | 0.8182 | 0.6145 | 0.8197 / 0.6128 | 51-61 |
| hybrid B, LVD (H2) | 98.8 M | 191 | 0.8021 | 0.6178 | 0.8055 / 0.6059 | (round 1: 0.55x E22) |
| hybrid B, Hydra init (H3, best) | 98.8 M | 191 | **0.8163** | **0.6192** | **0.8199** / 0.6075 | 41-45 |
| hybrid T at 640 (H6), B Hydra at 640 (H7) | 38.9 / 98.8 M | 116 / 295 | running | running | | |

## What round 2 shows

1. **SSL trunk + YOLO neck now beats the YOLO trunk clearly**: H3 (Hydra's task-tuned DINOv3 ConvNeXt-B + YOLO26s PAN + fused
   heads) is +0.014 at 8 px and +0.011 at 4 px over E22 at the sum point, and at the @8-chosen point (0.8199) it matches the
   stage-1 chain (published Hydra + tracer + learned decoding, 0.8201) in a single pass. H4 (ConvNeXt-S with generic LVD
   weights) is +0.016 / +0.006 over E22. Both gains are several times the ~+-0.003 seed noise at 8 px.
2. **Dense maps improve with the SSL trunk but stay below Hydra's**: support Dice / tip / base recall H3 0.666 / 0.783 / 0.776,
   H4 0.657 / 0.765 / 0.772, YOLO26s 0.636 / 0.734 / 0.750, Hydra 0.686 / 0.832 / 0.842. Starting from Hydra's backbone keeps
   part of its map quality; the generic LVD init gets there more slowly (H2 0.652 / 0.758 / 0.764).
3. **Bigger is not monotonic**: with LVD weights, S (60 M) beats B (99 M) by 0.016 at 8 px; T is clearly worse. B with LVD looks
   under-trained at 40 epochs with this LR (its monitor rose the slowest), while B from Hydra's weights is the best. So "a
   bigger backbone" helps only when the backbone already knows the task; for a fresh SSL init, S is the sweet spot here.
4. Cost: S = 4.2x E22's params, 2.3x its GFLOPs, ~0.6x its batched throughput; B = 6.9x / 3.6x / ~0.45x.

## Next (round 3)

1. Read H6 / H7 (`runs/chain5.log`): resolution test. H7 vs H3 = 640 vs 512 at the best config; H6 vs H4 = resolution vs width
   at equal FLOPs (116 vs 120).
2. If 640 helps: S at 640 (the best speed-accuracy candidate). If not: S with Hydra-like longer training (60-80 epochs) or B LVD
   with a higher backbone LR (0.3x head) to test the under-training reading of H2.
3. bench H6 / H7 / best only when at most one training runs on GPU1.

Round 2 closed 22:51 PST. H6 / H7 left running (chain5 evaluates them). No test file opened; nothing outside `ours_hc/fused/ssl` edited.

## Round 3 (started 2026-11-21 22:51 PST)

State at start: H6 (T at 640) and H7 (B Hydra at 640) at step ~2000 / 10120 (ep 8 monitors both behind their 512 parents:
H7 0.744 / 0.576 vs H3 0.757 / 0.578; H6 0.684 / 0.502 vs H1 0.696 / 0.498); GPU1 45 GB used (H6 12.6 + H7 15.5 + another
user's job 16.9), so no third run fits. Stopping H7 early to free its slot was not permitted, so both run to the end
(~03:30-05:00) and the round-3 launches wait for them.
- `code/chain6.sh` (running, `runs/chain6.log`): one hypothesis = **the SSL hybrids are under-trained at 40 epochs** (H4's
  monitor rose +0.006 @8 from ep 32 to 40, H3's +0.001; the YOLO-trunk E11 had flattened by ep 30). Test = warm-restart
  continuation, 16 more epochs at 0.3x every lr (head 1.2e-4, DINO 1.8e-5 with stage decay 0.8, neck 6e-5), 100-step warm-up,
  cosine to 3%, fresh EMA, same seed / recipe otherwise (the stage-1 E13 fine-tune recipe, but 16 epochs). On the YOLO trunk
  the same continuation gave +0.001 (E13), so a clear gain here means the SSL trunks had not converged.
  H8 = H4 ep040 + 16 ep (launched when chain5 has evaluated H6); H9 = H3 ep040 + 16 ep (launched when chain5 is done).
  Speed benches run only with one training on GPU1 (H6 + E22 before H8, H7 + E22 before H9), then chain6 evaluates H8 / H9.
- **A1 label-jitter probe** (CPU, val only, no training or selection; `analysis/label_noise_probe.py` -> `analysis/h3_probe.json`):
  the user's annotation-refinement question. H3's harness predictions (`best/val_preds.json`) rescored against val GT smoothed
  along arc length (Gaussian sigma 1-8 px, endpoints kept). The stored GT is already smooth: sigma 2 moves it 0.04 px on
  average, sigma 8 moves it 0.36 px (p90 0.62). F1 @2 / @4 / @8: raw 0.268 / 0.6185 / 0.8167; sigma 4 0.274 / 0.6208 / 0.8167;
  sigma 8 0.280 / 0.6243 / 0.8163. **Removing high-frequency jaggedness from the reference buys <= +0.006 at 4 px**, so
  jitter is not what limits the 4-px score.
- **A2 error anatomy** (`analysis/error_anatomy.py` -> `analysis/h3_anatomy.json`): of 3,651 arms matched at 8 px, 890 have
  Chamfer > 4 px (the 4-px misses). Distance from GT to prediction along the arm (median per arc decile, base -> tip):
  2.97, 2.33, 2.21, 2.22, 2.21, 2.08, 1.96, 1.78, 1.80, 1.78 px. Base-end error median 6.3 px, tip-end 3.1 px, mid-arm
  lateral offset 2.26 px (1.81 px for 4-px hits, **4.74 px for 4-px misses; 86% of the misses have a mid-arm offset > 3 px,
  90% an end error > 6 px**). So the 4-px misses are whole-curve lateral offsets plus base placement, i.e. where on a ~15-20 px
  wide arm the centreline / base sits. That is annotator convention, which a refiner (LLM or geometric) would have to
  change to help, and it is exactly the part that cannot be validated against the same humans.

| # | what (one change) | output | val (F1@8 / F1@4) | decision |
|---|---|---|---|---|
| H6 | **h6_t_lvd_640** (from round 2): H1 (ConvNeXt-T, LVD) at 640 input instead of 512; 116 GFLOPs = S at 512; 21:42-04:00 (6.3 h, 2.0-2.4 s/step) | `runs/h6_t_lvd_640/`, `runs/bench_r3_*` | monitor ep 8/16/24/32/40: 0.684 / 0.712 / 0.743 / 0.750 / 0.759 (H1 0.696 / 0.728 / 0.747 / 0.758 / 0.766). evalvar: NMS6 tau 0.21 0.7840 / 0.5725 (best @8); NMS6 tau 0.24 0.7831 / 0.5861 (best sum). **Harness (NMS6, tau 0.24): F1@8 0.7833 (P 0.871, R 0.712), F1@4 0.5861**; @2/3/5/6 0.250 / 0.451 / 0.665 / 0.717; Chamfer median 2.65 px. Oracle 0.933 / 0.716. Dense: Dice 0.637, tip / base 0.725 / 0.746. Bench (1 rep, beside H7): b1 / b16 / b32 34 / 49 / 48 crops/s, p50 29 ms (E22 same slot 43 / 111 / 75, 26 ms) | **rejected**: identical to H1 at 512 (0.7828 / 0.5862) for 1.5x the FLOPs, 0.6x the throughput. At equal compute, width (S at 512: 0.8182 / 0.6145) beats resolution by +0.035 / +0.028 |
| H7 | **h7_b_hydra_640** (from round 2, STILL RUNNING): H3 at 640 input | `runs/h7_b_hydra_640/` | monitor ep 8/16/24/32: 0.744 / 0.784 / 0.794 / **0.803** (@4 0.576 / 0.616 / 0.621 / **0.631**); H3 at 512: 0.757 / 0.788 / 0.792 / 0.802 (@4 0.578 / 0.612 / 0.618 / 0.624). Behind early, ahead from ep 24, +0.007 @4 at ep 32 | ~3 s/step; ends ~05:35, chain5 evaluates it, then chain6 benches it and launches H9 |
| H8 | **h8_s_lvd_ft16** (RUNNING): H4 ep040 + 16-epoch continuation at 0.3x lr (see chain6 above); `init ... missing [] unexpected []`, first-step loss 11.5 = H4's final 11.2 | `runs/h8_s_lvd_ft16/` | — | launched 04:07, ~2 s/step -> ends ~06:15; chain6 evaluates `ep016` |

## What round 3 shows (so far)

1. **Resolution does not help the small trunk; it may help the best one at 4 px.** H6 (T at 640) equals H1 (T at 512) at both
   tolerances, so the 4-px gap of T is width / features, not the stride-4 cell size; at equal FLOPs S at 512 is far better
   (+0.035 / +0.028). H7 (B Hydra-init at 640) trailed H3 early but leads from ep 24 and by +0.007 at 4 px at ep 32: the
   resolution test at the best config is still open (it costs 295 vs 191 GFLOPs).
2. **The user's annotation-refinement idea, measured instead of guessed** (A1 / A2 above): the stored val polylines are already
   smooth (8-px Gaussian smoothing moves them 0.36 px and buys +0.006 at 4 px), and the 4-px misses are lateral whole-arm
   offsets (median 4.7 px mid-arm) plus base placement (median base-end error 6.3 px). So "de-jaggedising" human lines would
   not change the score. What would is re-deciding where the centreline / base lies, which is annotator convention, and a
   refined label set could only be validated indirectly: (a) train on refined train labels, score on the untouched human
   val labels (an improvement there is real, because val noise is independent of the refiner); (b) double-annotate a small
   val subset and check that refined-A is closer to independent human B than raw A is (noise reduction shows up against an
   independent annotator). A pixel-exact LLM refiner is doubtful at the ~2 px level that matters; a geometric refiner (snap
   to the network's own midline or image ridge) is the cheaper first test with the same validation. Not run (no external API
   calls were made).

Round 3 closed ~04:50 PST 2026-11-22. Running: H7 (ends ~05:35), H8 (ends ~06:15); chain5 evaluates H7, chain6 benches H7,
launches H9 (H3 ep040 + 16-epoch continuation) when chain5 is done (~06:00, ends ~08:30), and evaluates H8 / H9.
No test file opened; nothing outside `ours_hc/fused/ssl` edited; GPU1 only.

## Next (round 4)

1. Read H7 (`runs/h7_b_hydra_640/ep040_*`): if it beats H3 at the sum point, it is the new best (`best/`), else 512 stays.
2. Read H8 / H9 (`ep016_*`): a gain >= +0.005 over H4 / H3 means the SSL hybrids were under-trained at 40 epochs.
3. Fill `sweep.json`, refresh `best/` and run `by8.sh` (harness at the F1@8 tau) for the winner; bench the winner beside E22.

## Round 4 (started 2026-11-22 04:13 PST; last round)

State at start: H7 (B Hydra-init at 640) at step 8800 / 10120 (~3 s/step, ends ~05:20), H8 (S + 16-epoch continuation)
at step 150 / 4048 (~2.2 s/step, ends ~06:40); GPU1 45.1 GB used (H7 15.5 + H8 12.8 + another user's job 16.8). chain5
evaluates H7; chain6 then benches H7 beside E22, launches H9 (H3 + 16-epoch continuation, ends ~09:00) and evaluates H8 / H9.
Round 3 closed earlier than its note says (04:13, not 04:50).
- H7 finished 05:17: no-NMS monitor ep 40 **0.8067 / 0.6398** (H3 ep 40: 0.8032 / 0.6219; +0.004 / +0.018). chain5 evaluates it.
- `code/chain7.sh` (running, `runs/chain7.log`) replaces chain6 (stopped 05:19 while it waited; it had launched H8). Same
  under-training hypothesis, same continuation recipe; the Base continuation H9 now starts from the better Base parent: if
  H7's harness sum beats H3's 1.4355, H9 = H7 ep040 + 16 ep at 640 (`h9_b_hydra640_ft16`, ~3.4 h), else H3 + 16 ep at 512
  (`h9_b_hydra_ft16`). Also benches H7 beside E22 (one training running) and evaluates H8 / H9 when they end.

| # | what (one change) | output | val (F1@8 / F1@4) | decision |
|---|---|---|---|---|
| H7 | **h7_b_hydra_640** (from round 2): H3 (B, Hydra-backbone init) at 640 input instead of 512; 295 GFLOPs; 21:33-05:17 (7.7 h) | `runs/h7_b_hydra_640/`, `best/`, `runs/bench_r4_*` | monitor ep 8/16/24/32/40: 0.744 / 0.784 / 0.794 / 0.803 / **0.807** (@4 0.576 / 0.616 / 0.621 / 0.631 / **0.640**; H3 ep 40 0.803 / 0.622). evalvar: NMS6 tau 0.25 0.8261 / 0.6268 (best @8); NMS5 tau 0.29 0.8212 / 0.6387 (best sum). **Harness (NMS5, tau 0.29): F1@8 0.8204 (P 0.894, R 0.758), F1@4 0.6371**; @2/3/5/6 0.276 / 0.506 / 0.717 / 0.768. **Harness at the @8-chosen point (NMS6, tau 0.25): 0.8251 / 0.6274** (stage-1 chain 0.8201 / 0.608). Oracle 0.928 / 0.728 (H3 0.933 / 0.733). Dense: Dice 0.666, tip / base recall6 0.787 / **0.806** (H3 0.783 / 0.776; Hydra 0.832 / 0.842), base error median 6.3 px. Bench (1 rep, beside H8 + another user's job): b1 / b16 / b32 25 / 35 / 37 crops/s, p50 42 ms (E22 same slot 57 / 88 / 92, 19 ms) | **new best single checkpoint**: sum 1.4575 vs H3 1.4355 (+0.004 @8, **+0.018 @4**); at the @8 point it beats the stage-1 two-model chain by +0.005 / +0.019. The 512 input did cost 4-px accuracy at the best config (but not for Tiny, H6). Cost: 1.55x H3's GFLOPs, ~0.4x E22's batched throughput. `best/` = H7 (H3's files moved to `best/prev_h3/`) |
| H9 | **h9_b_hydra640_ft16** (RUNNING, chain7): H7 ep040 + 16-epoch continuation (0.3x lr, 100-step warm-up, fresh EMA; `--dinsize 640 --grad_ckpt 2`); `init ... missing [] unexpected []`, first-step loss 9.9 = H7's final ~9.8 | `runs/h9_b_hydra640_ft16/` | — | launched 05:25; ~3 s/step -> ends ~08:50; chain7 evaluates `ep016` |
- `code/chain8.sh` (running, `runs/chain8.log`): **H10 = h10_s_lvd_ft16_640**, one hypothesis: the 640 input that helped
  Base also helps Small. H8's recipe (H4 ep040 + 16-epoch continuation) at `--dinsize 640` (`--grad_ckpt 2`, same math);
  one change vs H8. GFLOPs at 640 (harness `complexity.py`, CPU, cuda_graph off): S **185.4** (= H3's 190.5), so it also
  compares Small-at-640 with Base-at-512 at equal compute. Launched when chain7 has evaluated H8 (~06:45, ~3 h).
- **A3 error anatomy of H7** (`analysis/error_anatomy.py best/val_preds.json` -> `analysis/h7_anatomy.json`, CPU, val): where
  the 640 input's +0.018 @4 comes from. Matched at 8 px 3,643 (H3 3,651); 4-px misses among them **813 (H3 890, -9%)**;
  base-end error median 6.04 px (H3 6.26), tip-end 3.11 (3.14), mid-arm lateral offset 2.19 (2.26). The GT-to-prediction
  distance profile drops ~0.1 px at every arc decile (base decile 2.83 vs 2.97). So the finer input gives a small, uniform
  tightening of the whole curve, not a fix of one failure mode; the remaining misses keep H3's anatomy (85% mid-arm offset
  > 3 px, 89% an end > 6 px).
| H8 | **h8_s_lvd_ft16** (from round 3): H4 ep040 + 16-epoch continuation at 0.3x lr (100-step warm-up, fresh EMA); 04:07-06:33 (2.4 h) | `runs/h8_s_lvd_ft16/` | monitor ep 8/16: 0.796 / 0.797 (@4 0.625 / 0.623; H4 ep 40 0.8015 / 0.6226). evalvar: NMS6 tau 0.21 0.8159 / 0.6054 (best @8); NMS5 tau 0.26 0.8099 / 0.6180 (best sum). **Harness (NMS5, tau 0.26): F1@8 0.8092 (P 0.884, R 0.746), F1@4 0.6181**; @2/3/5/6 0.264 / 0.478 / 0.704 / 0.755; Chamfer median 2.57 px; group-macro 0.734 (H4 0.755). Oracle 0.938 / 0.772 (H4 0.942 / 0.772). Dense: Dice 0.660, tip / base 0.765 / 0.776 (H4 0.657 / 0.765 / 0.772) | **rejected; the under-training reading fails for Small**: -0.009 @8, +0.004 @4 vs H4 (sum 1.4273 vs 1.4327). The dense maps and the GT-anchor oracle barely move, so more steps at a lower lr do not buy features; the 8-px loss is in which curves are proposed / kept. H4 stays the Small row |
| H10 | **h10_s_lvd_ft16_640** (RUNNING, chain8): H8's recipe at 640 input (one change vs H8); 185 GFLOPs | `runs/h10_s_lvd_ft16_640/` | init clean (`missing [] unexpected []`); first-step loss 12.7 (H8 at 512: 11.5) | launched 06:39, GPU1 46.0 GB used; ends ~09:50; chain8 evaluates it after chain7 |
| H9 | **h9_b_hydra640_ft16**: H7 ep040 + 16-epoch continuation (0.3x lr, 100-step warm-up, fresh EMA) at 640; 05:25-08:38 (3.2 h) | `runs/h9_b_hydra640_ft16/`, **`best/`**, `runs/bench_r4_*_c{1,2}` | monitor ep 8/16: 0.811 / 0.815 (@4 0.634 / 0.634; H7 ep 40 0.807 / 0.640). evalvar: NMS6 tau 0.25 0.8266 / 0.6245 (best @8); NMS5 tau 0.31 0.8219 / 0.6378 (best sum). **Harness (NMS5, tau 0.31): F1@8 0.8218 (P 0.900, R 0.756), F1@4 0.6391**; @2/3/5/6 0.279 / 0.506 / 0.722 / 0.771; Chamfer median 2.52 px; group-macro 0.756. **Harness at the @8-chosen point (NMS6, tau 0.25): 0.8269 / 0.6248.** Oracle 0.927 / 0.728. Dense: Dice **0.671**, tip / base recall6 0.792 / **0.807** (Hydra 0.686 / 0.832 / 0.842). Re-run through `best/predictor.py` + `best/config.json` reproduces 0.8218 / 0.6391. Bench (2 reps, E22 interleaved, beside H10 + another user's job): b1 / b16 / b32 22.5 / 33.6 / 34-35 crops/s, p50 43 ms (E22 47-48 / 76-81 / 101-103, 20 ms) | **best single checkpoint by the val sum** (1.4609 vs H7 1.4575): +0.001 / +0.002 over H7, i.e. a tie within the ~+-0.003 noise; the under-training reading fails for Base too (as for Small, H8). `best/` = H9 (H7's files in `best/prev_h7/`, H3's in `best/prev_h3/`). Over the stage-1 two-model chain (0.8201 / 0.608): +0.007 / +0.017 at the @8 point, in one pass, at ~0.4x E22's throughput |
| H10 | **h10_s_lvd_ft16_640**: H8's recipe at 640 input (one change vs H8); 185 GFLOPs; 06:39-09:15 (2.6 h) | `runs/h10_s_lvd_ft16_640/` | monitor ep 8/16: 0.795 / 0.793 (@4 0.622 / 0.623; H8 0.796 / 0.797, 0.625 / 0.623). evalvar: NMS5 tau 0.23 0.8156 / 0.6098 (best @8); NMS5 tau 0.26 0.8120 / 0.6176 (best sum). **Harness (NMS5, tau 0.26): F1@8 0.8121 (P 0.877, R 0.756), F1@4 0.6174**; @2/3/5/6 0.271 / 0.488 / 0.697 / 0.753; Chamfer median 2.54 px; group-macro 0.749. Oracle 0.936 / 0.768. Dense: Dice 0.660, tip / base 0.771 / 0.779 | **rejected**: ties H8 (+0.003 @8, -0.001 @4). 640 helps Base (H7 vs H3, +0.018 @4) but neither Tiny (H6) nor Small (H10). At ~equal compute (185 vs 191 GFLOPs), Base at 512 (H3 0.8163 / 0.6192) is ahead of Small at 640 |

## Speed-accuracy after round 4 (val harness, sum-chosen operating point; `sweep.json` rows + `curve_summary`)

| trunk (best run per size) | params | GFLOPs | F1@8 | F1@4 | @8-chosen point | b16 crops/s (same round, shared GPU1) |
|---|---|---|---|---|---|---|
| YOLO26s (E22, stage 1) | 14.3 M | 52.5 | 0.8024 | 0.6084 | — | r4: 76-88 |
| T, LVD, 512 (H1) | 38.9 M | 76 | 0.7828 | 0.5862 | — | r1: 0.75x E22 |
| S, LVD, 512 (H4) | 60.5 M | 120 | 0.8182 | 0.6145 | 0.8197 / 0.6128 | r2: ~0.6x E22 |
| B, LVD, 512 (H2) | 98.8 M | 191 | 0.8021 | 0.6178 | 0.8055 / 0.6059 | r1: 0.55x E22 |
| B, Hydra init, 512 (H3) | 98.8 M | 191 | 0.8163 | 0.6192 | 0.8199 / 0.6075 | r2: ~0.45x E22 |
| **B, Hydra init, 640, +16 ep (H9, best)** | 98.8 M | 295 | **0.8218** | **0.6391** | **0.8269 / 0.6248** | r4: 34 (0.4x E22) |
| rejected: T at 640 (H6), S +16 ep (H8), S at 640 +16 ep (H10), B 640 without +16 ep (H7, tie with H9) | | | 0.7833 / 0.8092 / 0.8121 / 0.8204 | 0.5861 / 0.6181 / 0.6174 / 0.6371 | | |

Targets: stage-1 two-model chain 0.8201 / 0.608; YOLO26s-pose 0.7993 / 0.5964. H9 beats both in a single pass.

## What round 4 shows

1. **Input resolution matters at the best config only.** H7 (Base, Hydra init, 640) beats H3 (512) by +0.004 @8 and +0.018
   @4; the error anatomy (A3) shows a uniform ~0.1 px tightening along the arm and 9% fewer 4-px misses. 640 did nothing for
   Tiny (H6) or Small (H10): the small trunks are short of features, not of resolution.
2. **The SSL hybrids are not under-trained at 40 epochs.** 16 more epochs at 0.3x lr: Small -0.009 / +0.004 (H8), Base-640
   +0.001 / +0.002 (H9). Dense maps tick up a little (H9 Dice 0.671, base recall 0.807), but end-to-end F1 does not move
   beyond noise. H9 is kept as the best single checkpoint only because it has the highest val sum; it is a tie with H7.
3. **On the user's hypothesis (SSL data + YOLO structure):** confirmed in its practical form. A DINOv3 ConvNeXt trunk feeding the
   YOLO26s PAN and the fused heads beats the YOLO26s trunk (E22) by +0.019 @8 and +0.031 @4 (H9), and beats the stage-1
   Hydra + tracer chain by +0.007 / +0.017 at the @8 point, in one network pass. But the best trunk is the one already
   trained on this task (Hydra's backbone), and with generic LVD weights the gain is smaller (S: +0.016 / +0.006) and does
   not grow with size (B LVD under S). Dense maps still trail the published Hydra (Dice 0.671 vs 0.686; tip / base recall
   0.792 / 0.807 vs 0.832 / 0.842).
4. **On the backbone-size question:** yes, the small YOLO trunk leaves accuracy on the table (+0.019 / +0.031 for B at 640),
   but at a price: 6.9x the params, 5.6x the GFLOPs, ~0.4x the batched throughput and ~2x the batch-1 latency (43 vs 20 ms on
   the shared A6000). Small at 512 (H4) is the cheaper middle point: +0.016 / +0.006 for 2.3x the GFLOPs, ~0.6x throughput.

## Possible follow-ups (not run; budget ended)

- Small trained from a task-tuned init (e.g. distil Hydra's / H9's trunk into ConvNeXt-S), since task-tuned init was worth
  ~+0.015 @8 at Base (H3 vs H2) and Small at 640 alone gave nothing.
- The remaining 4-px misses are whole-curve lateral offsets plus base placement (A2 / A3), i.e. annotator convention; a label
  refiner (geometric snap first, LLM later) can only be validated by training on refined train labels and scoring on untouched
  human val labels, or against a second annotator on a val subset (round 3).

Round 4 closed 2026-11-22 ~09:30 PST. Nothing left running (chain5-8 done). No test file opened; nothing outside
`ours_hc/fused/ssl` edited; GPU1 only. `best/` = H9 (`h9_b_hydra640_ft16_ep016.pt`, `config.json` sum point, `config_by_f1_8.json`).
