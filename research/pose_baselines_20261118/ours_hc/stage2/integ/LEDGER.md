# Stage-2 integrator ledger (2026-11-21, 00:38-01:35 PST; GPU1 + GPU0, A6000s shared with other agents)

Rules kept: val only for scoring/selection; every fitted part fitted on train (train1000 or refreshed train
generations); no test file opened; nothing in CORE/, SCRIPTS/ or other directions' code edited. My code:
`integ/eval_i.py` (copy of D_hydra/eval_d.py = stage2/eval_tracer.py + explicit caches; writes integ/runs),
`integ/scripts/{check_maps.py, ablate.py, bench_rest.sh}`. Verification runs that had to use a direction's own
script wrote into that direction's folder with an `integ_` prefix (A_regime/runs/integ_*, C_mutual/runs/integ_*,
B_heads/runs/integ_*, B_heads/data/integ_ens4_val.pkl).

## 1. Verification of each direction's best (same commands, val)

| direction | run | chain F1@8 | F1@4 | claimed | verdict |
|---|---|---|---|---|---|
| A_regime | soup5ft (eval_regime.py, `A_regime/runs/integ_V_soup5ft`) | 0.8183 | 0.6069 | 0.8183 / 0.6069 | reproduced |
| A_regime | L1_warp_6x2000 cycle 6 (new, `A_regime/runs/integ_L1_g0006`) | 0.8189 | 0.6084 | (not evaluated before) | same cluster as every tracer fine-tune; no gain |
| B_heads | H2 a_qual t0.65, published maps (evalh.py) | 0.8210 | 0.6101 | 0.8210 / 0.6101 | reproduced |
| B_heads | T5 Hens4 on ms100_125 a_avgA t0.6 (evalh.py) | 0.8237 | 0.6339 | 0.8237 / 0.6339 | reproduced |
| C_mutual | m2_union_pub1_r20 (eval_mutual.py, `C_mutual/runs/integ_V_m2_union_pub1_r20`) | 0.8203 | 0.6070 | 0.8203 / 0.6070 | reproduced |
| D_hydra | pubtracer_ens4e120_tta8 (eval_i.py, `integ/runs/V_D_ens4e120_tta8`) | 0.8316 | 0.6366 | 0.8316 / 0.6366 | reproduced; val_preds.json byte-identical to D's |

## 2. Compatibility / combinations (no new training)

| # | combination | F1@8 | F1@4 | vs D (ens4e120_tta8, published tracer) | decision |
|---|---|---|---|---|---|
| X1 | A's soup5ft tracer on D's ens4e120_tta8 maps, chain refit (`integ/runs/X_soup5ft_on_ens4`) | 0.8300 | 0.6357 | -0.0016 / -0.0009 | reject (as D's H11: a fine-tuned tracer does not help on TTA maps) |
| X2 | B's 4 QualHeads (Hens4) on D's ens4e120 val candidates; score = mean(HistGB, heads) ('a_avg'), EndFix ends, thr 0.65 default (`B_heads/runs/integ_Hens4_on_ens4`) | 0.8309 | **0.6411** | -0.0006 [-0.0039,+0.0022] / **+0.0045 [+0.0013,+0.0073]**, P(<=0) 0.004 | **adopt** |
| X2b | same, thr 0.6 | 0.8319 | 0.6387 | +0.0003 / +0.0021 [-0.0005,+0.0045] | not chosen (val-tuned thr) |
| X2c | heads score alone (a_qual) thr 0.6 / 0.65 | 0.8294 / 0.8269 | 0.6411 / 0.6423 | -0.0022 / +0.0045 at thr 0.6 | not chosen (8 px loss) |
| X2d | a_avgA (ends = mean EndFix/EndHead) thr 0.65 | 0.8305 | 0.6411 | | not chosen (EndHead adds nothing) |
| X2e | frontier check: base chain at thr 0.6/0.65/0.7/0.75 (dup 0.4) | 0.8307/0.8316/0.8294/0.8246 | 0.6329/0.6366/0.6399/0.6415 | | the heads move the P/R frontier up by ~+0.003 at 4 px at equal 8 px; the rest of +0.0045 is the calibration shift |

Training of a combination candidate was not started: the only cheap combo with a significant gain (X2) needs no
training, and the remaining ideas (a tracer or heads trained on ensemble-TTA refreshed generations; out-of-fold
Hydras) were already shown not to help (D H11, B T3) or cost ~22 h per Hydra run, outside the 6-h budget.

## 3. Frozen stage 2: `stage2/final/`

- `predictor.py` (common Predictor interface; core_snapshot code; Hydra ensemble D4 TTA, published tracer WIDE
  trace through the instrumented copy `itrace.py`, HistGB rescore + QualHead averaging, learned pair NMS, EndFix),
  `qual.py`, `heads.py`, `s1fit/` (copied stage-2 chain code), `config.json` (final),
  `config_ens4_noheads.json` (D only), `config_published_tta8.json` (published weights only, 8 passes).
- Checkpoints (hard links, sha256 in `MANIFEST.json`): `hydras/{seed0_published, seed2_final, seed1_final,
  seed0_epoch120}.pt` (all four configs carry the frozen train_index_sha256 cd8c6f9e, checked), `tracer.pt`
  (= MODELS/tracer.pt), `heads/*.pt` (B_heads H2, H2s1, H3, H6), `models.pkl` (chain parts refit on train1000
  ens4e120_tta8 maps), `models_published_tta8.pkl`.
- Map check (`integ/scripts/check_maps.py`): predictor maps vs D's cache on 8 val crops: geometry logits max |diff|
  0.005, mean 3e-4 (AMP, batch size), embeddings 0.003.

End-to-end (`harness/run_predictor.py --batch 16` + `harness/score.py` + `hc.score`), val:

| config | P8 | R8 | F1@8 | P4 | R4 | F1@4 | F1@2 | cache-based equivalent |
|---|---|---|---|---|---|---|---|---|
| **final** (config.json) | 0.9124 | 0.7634 | **0.8313** | 0.7040 | 0.5890 | **0.6414** | 0.2842 | X2 0.8309 / 0.6411 (boot delta +0.0003 / +0.0003) |
| ens4, no heads | 0.8987 | 0.7740 | 0.8317 | 0.6880 | 0.5926 | 0.6368 | 0.2807 | 0.8316 / 0.6366 |
| published weights, D4 TTA | 0.8842 | 0.7696 | 0.8229 | 0.6712 | 0.5843 | 0.6247 | 0.2715 | 0.8232 / 0.6250 |

## 4. Ablations (val, paired group bootstrap, 180 split groups, 2000 draws; `final/ablation_val.json`)

Point F1 (2/3/4/5/6/8 px): final 0.2842/0.5042/0.6414/0.7233/0.7736/0.8313; stage 1 e2e 0.2551/0.4690/0.6080/
0.6967/0.7512/0.8201; published 0.2364/0.4496/0.5853/0.6733/0.7291/0.8015; YOLO26s-pose 0.2517/0.4648/0.5964/
0.6738/0.7316/0.7993.

| delta (95% CI) | 2 px | 3 px | 4 px | 5 px | 6 px | 8 px |
|---|---|---|---|---|---|---|
| final - stage 1 | +0.029 [+0.018,+0.041] | +0.035 [+0.025,+0.045] | +0.033 [+0.023,+0.045] | +0.027 [+0.018,+0.035] | +0.023 [+0.014,+0.031] | +0.011 [+0.005,+0.018] |
| final - published | +0.048 [+0.036,+0.060] | +0.055 [+0.044,+0.065] | +0.056 [+0.046,+0.067] | +0.050 [+0.041,+0.060] | +0.045 [+0.035,+0.054] | +0.030 [+0.021,+0.038] |
| final - YOLO26s-pose | +0.033 [+0.018,+0.045] | +0.039 [+0.020,+0.056] | +0.045 [+0.027,+0.061] | +0.050 [+0.035,+0.064] | +0.042 [+0.028,+0.056] | +0.032 [+0.021,+0.043] |
| final - ens4 no heads (heads) | +0.004 [+0.002,+0.005] | +0.005 [+0.003,+0.007] | +0.005 [+0.002,+0.008] | +0.004 [+0.001,+0.008] | +0.002 [-0.001,+0.006] | -0.000 [-0.004,+0.003] |
| ens4 no heads - stage 1 (maps) | +0.026 [+0.014,+0.037] | +0.030 [+0.020,+0.040] | +0.029 [+0.019,+0.039] | +0.022 [+0.014,+0.031] | +0.020 [+0.012,+0.028] | +0.012 [+0.006,+0.018] |
| published-TTA8 - stage 1 | +0.016 [+0.008,+0.025] | +0.024 [+0.015,+0.033] | +0.017 [+0.009,+0.025] | +0.010 [+0.003,+0.017] | +0.012 [+0.005,+0.018] | +0.003 [-0.003,+0.009] |
| published-TTA8 - YOLO | +0.020 [+0.006,+0.034] | +0.028 [+0.010,+0.044] | +0.028 [+0.011,+0.044] | +0.033 [+0.018,+0.046] | +0.031 [+0.018,+0.045] | +0.024 [+0.014,+0.033] |
| ens4 - published-TTA8 (extra 3 Hydras) | +0.009 [+0.002,+0.017] | +0.007 [-0.001,+0.013] | +0.012 [+0.005,+0.020] | +0.013 [+0.007,+0.020] | +0.009 [+0.003,+0.015] | +0.009 [+0.004,+0.014] |
| stage 1 - YOLO (reference) | +0.003 [-0.010,+0.017] | +0.004 [-0.016,+0.022] | +0.012 [-0.006,+0.028] | +0.023 [+0.009,+0.037] | +0.020 [+0.006,+0.034] | +0.021 [+0.010,+0.032] |

## 5. Cost

Inference, val 478 crops, `run_predictor.py --bench --batch-sizes 16`, GPU1 (RTX A6000, a ~1.5 GB / ~18%-util lab
job also on it), images pre-decoded:

| config | Hydra passes / crop | crops/s @ b16 | ms / crop | vs stage 1 | GPU memory (nvidia-smi) |
|---|---|---|---|---|---|
| stage 1 (hydra.pt fp32, 1 pass) | 1 | 11.71 | 85 | 1x | |
| published weights D4 TTA (AMP) | 8 | 6.03 | 166 | 1.9x | |
| ens4 D4 TTA (AMP), no heads | 32 | 1.99 | 503 | 5.9x | |
| **final** (ens4 + QualHeads) | 32 | 2.03 | 493 | 5.8x | ~4.9 GB |

The heads cost nothing measurable; the 32 Hydra passes dominate. Load time 9 s (four 727-MB checkpoints).

Training GPU time of stage 2 (wall-clock on shared A6000s, from the direction ledgers and logs; approximate):

| part | training | other GPU work (caches, generations, collections) |
|---|---|---|
| setup | F1/F2 fixed-cache 4,000 upd ~47 min, F3 29 min, F4 29 min, smoke ~5 min: ~1.8 h | train_cache 44 min, g0031 6.5 min |
| A_regime | A1 46 min, A2 2 x crash at upd 920 ~56 min, A2b 25, A3 58 (+7 gen), A4 50, A5 ~35 (stopped), L1 6 cycles 2 h 39 min: ~7.3 h | degradation studies |
| B_heads | 10 head trainings, 94-228 s each: ~0.4 h | g0032 6.5 min, candidate collections ~1 h, HistGB probes |
| C_mutual | m1 54, m2 60, m3 57, m4 52 min: ~3.7 h | |
| D_hydra | Hydra head fine-tune H3 ~33 min, TTA tracer fine-tune H11 2 h 22 min (+17 min TTA generation): ~3.2 h | ~3.5 h of TTA/ensemble map caches |
| integrator | none | evals ~40 min, e2e + timing ~25 min |
| **total** | **~16.5 GPU-h** | ~6 GPU-h, plus ~5 GPU-h of eval_tracer-style evaluations |

The final configuration itself trained only the four QualHeads (~10 min) on ~1.5 h of generated train data; the
seed-1 / seed-2 / epoch-120 Hydras were trained before stage 2 (frozen-split seed runs, ~24 h each) and are
unpublished.

## 6. Decisions made on val

About 300 val-scored configurations exist across stage 2 (setup 9, A 13, B ~200 head/threshold variants, C 16,
D 35 chain runs + ~15 CPU fusion variants, integrator 5 evals + 27 head/threshold rows). The final configuration
rests on these val selections: (1) D_hydra chose ens4e120_tta8 among ~35 map configurations (its gain over stage
1 is large against that: +0.012 / +0.029, CIs well clear of 0, and grows monotonically with averaging, so it is
not a single lucky pick); (2) stage-1's thr 0.65 / dup 0.4 and WIDE overrides were kept, not re-tuned; (3) B_heads
chose the patch-only QualHead recipe and the 4-head ensemble on val; (4) the integrator chose 'a_avg' at the
default threshold among 8 head variants on ens4 maps. Choice (4) replicated the same-sign 4-px gain that B found on
two other map styles (TTA8 +0.0045, ms100_125 +0.0035), but about two thirds of it is a calibration shift; treat
+0.002-0.005 at 4 px from the heads as optimistic. The comparison with YOLO26s-pose (+0.045 at 4 px, +0.032 at 8
px) has a margin an order of magnitude larger than these selection effects.
