# A_regime ledger: fine-tune the tracer for the stage-1 decoding regime (GPU1, shared)

Folder `$A = .../ours_hc/stage2/A_regime`. Rules as stage 2: fit/train on train only (train1000 is a train subset),
select on val only, no test file opened. Nothing in CORE/SCRIPTS/stage2 code edited; copies live here:
- `scripts/train_regime.py`: copy of `stage2/scripts/train_noodle_tracer.py` + regime options
  (`--teacher-tip-threshold`, `--dup-invalid`, `--state-class-weights`, `--invalid-weight`; the stock
  `--terminate-radius-px`, `--endpoint-weight`, `--rollout-chunk-steps` were already there).
- `ft.sh NAME EPOCHS STEPS [args]`: launcher (refresh_study g0031, --no-augment, lr 3e-5 constant, rollout 0.3 from
  the start, init MODELS/tracer.pt, seed 20261120, i.e. the stage-2 F3 recipe).
- `eval_regime.py`: copy of `stage2/eval_tracer.py`; identical by default, plus `--fit-gen GEN_DIR[:all]` (fit the
  stage-1 parts on refreshed-generation train crops instead of cache_train1000) and `--fit-both`. Writes to
  `A_regime/runs/<name>` and `A_regime/results.jsonl`.
- `analysis/fail.py`, `analysis/recall.py`, `analysis/basediag.py`: val failure analyses (scoring only).

Reference (stage 2 R1, published tracer, refit chain): **0.8203 / 0.6091** (P8 0.8762 R8 0.7711); plain 0.8015 / 0.5853.
Stage-2 F3 (same recipe, unchanged loss, 2000 upd): 0.8170 / 0.6076.

## Round 1 (2026-11-20 17:47-21:15 PST)

### Failure analysis of the stage-1 chain on val (published tracer, `runs/published_refit`)

4,801 GT arms; chain matches 3,702 at 8 px and 2,749 at 4 px.
- 8-px misses (1,099): 447 have a WIDE candidate within 8 px that selection dropped (292 score < thr, 50 pair-NMS
  suppressed); 652 have no candidate within 8 px: 357 have no tip peak >= 0.1 within 12 px of the GT tip (Hydra tip
  miss, the tracer cannot help), 295 have a peak but the walk from it misses (all stop at "base"; cost 8-12 px for
  159, 12-20 for 105, > 20 for 26; length ratio median 0.98, 15% < 0.7, 21% > 1.3). Lost walks: 0 of 6,842
  candidates, so emit_lost cannot add recall.
- 8-not-4 (953 arms): only 100 have any WIDE candidate within 4 px, so the candidate geometry, not selection, limits
  F1@4. Their median base error 10.1 px (62% > 8 px), tip 5.2 px, interior distance 5.0 px.
- Signed end errors on 8-px matches (`basediag.py`): plain decode base along-arm median +2.1 px short (40% short by
  > 4 px, 20% overshoot by > 4 px), perpendicular median 2.6 px (34% > 4 px); EndFix removes the bias (median +0.3)
  but not the scatter (base distance median 6.4 px). Tips: median 0.4 px short, perp 1.5 px.
- False positives (523): 103 duplicates of a matched GT, 287 near (chamfer <= 16), 133 far.
- Lateral error source (`ridge.py`, 86k interior GT points of 8-px chain matches): Hydra's centreline ridge (argmax of
  sigmoid centreline across the GT normal) sits median 2.25 px (mean 2.98) from the GT; the prediction sits 2.15 px
  (mean 2.79) from it and follows the ridge (corr 0.60, residual median 0.91 px). The interior geometry error is
  Hydra's, inherited by the walker; a tracer can only beat it by reading the RGB.
Reading: duplicates/spurious seeds are a minor part (the pair NMS already handles them); the errors are walk geometry,
mostly at the base, and Hydra tip misses.

### Experiments

| # | run | hypothesis / change | train cost | chain F1@8 | chain F1@4 | plain F1@8 / @4 | vs R1 (boot) | decision |
|---|---|---|---|---|---|---|---|---|
| E0a | pub_fitg31 | fit the stage-1 parts on refreshed g0031 versions of the train1000 crops (hoping for val-like map noise); published tracer | 0 (eval 379 s) | 0.8177 | 0.6033 | 0.8015 / 0.5853 | -0.0026 [-0.0053,+0.0002] / -0.0058 [-0.0104,-0.0012] | reject: refreshed train crops are as clean as cached ones (train1000 WIDE pos8 0.940 vs 0.938) |
| E0b | pub_tta_x | geometry TTA: average each walk with the walk from the same seed on x-flipped maps (dx sign flipped), mean if within 6 px | 0 (eval 611 s) | 0.8164 | 0.5941 | 0.7991 / 0.5738 | -0.0039 [-0.0080,-0.0002] / -0.0150 [-0.0236,-0.0077] | reject: the tracer is not flip-equivariant at 4 px (flipped-only plain decode 0.7958 / 0.5505; without the dx sign flip 0.506, so the transform is right) |
| E0c | ens_pub_f3_f4 | tracer ensemble: average each published walk with the F3 and F4 fine-tunes' walks from the same seed (mean, 6 px agreement) | 0 (eval 961 s) | 0.8199 | 0.6083 | 0.8011 / 0.5862 | -0.0004 [-0.0035,+0.0030] / -0.0009 [-0.0050,+0.0031] | reject: no gain, 3x trace cost; the fine-tunes walk almost identically |
| A1 | A1_seeds | seed regime: teacher seeds from tip peaks >= 0.1 (as WIDE), and unassigned peaks whose nearest GT tip (< 20 px) is already taken become INVALID (stock: ignored); g0031, 2000 upd, lr 3e-5 (= F3 + these two changes) | 2000 upd, 46 min (GPU shared) | 0.8152 | 0.5997 | 0.7901 / 0.5944 | (vs F3 0.8170 / 0.6076: worse) | reject: the step-0 head cannot tell the best of several peaks 4-10 px apart from a duplicate, so it hedges (in-trainer free-rollout recall 0.68 vs 0.76 for F3); the chain overrides it anyway (invalid 1.01) and pair NMS already removes duplicates |
| A2 | A2_base (died twice) | base regime: terminate radius 4->2 px, endpoint loss weight 1, rollout chunk 16->48 steps | died at update 920 both times (1 x 2000 and 2 x 1000 epochs): CUDA OOM on GPU1 while other agents' jobs filled it; the same update both times, so one crop's long 48-step BPTT chunk needs a memory spike | | | | | not evaluated; retry with chunk 32 or on a quieter GPU. Low priority: EndFix already removes the base bias (median +0.3 px), the base error left is scatter |
| A3 | A3_deg15mix (e1, e2) | train on a pixel-DEGRADED refreshed generation g0045 (`gen_degraded.py`, per-image level U(0,1.5): down/up-scale to >= 0.15, blur, JPEG, noise, x4 colour jitter; hydra.pt rerun), unchanged loss, 2 x 1000 upd | gen 7 min + 2000 upd 58 min | e1 0.8163, e2 0.8178 | e1 0.6027, e2 0.6057 | e1 0.8004 / 0.5891, e2 0.8028 / 0.5888 | vs R1: e1 -0.0040 [-0.0079,-0.0003] / -0.0064 [-0.0121,-0.0008]; e2 -0.0025 [-0.0061,+0.0008] / -0.0034 [-0.0093,+0.0016]. vs F3: e2 +0.0008 [-0.0025,+0.0040] / -0.0018 [-0.0080,+0.0035] | reject: neutral; degraded maps are not val-like maps |
| A4 | A4_warp4_blur1 (e1, e2) | map-corruption regime: smooth random warp (<= 4 px, 6x6 control grid, p 0.7) + blur (sigma <= 1, p 0.5) of the Hydra maps only, RGB and GT unchanged, so the walker must read RGB for precise geometry (val ridge error 2.75 px vs 1.5 on train); g0031, 2 x 1000 upd | 2000 upd ~50 min | e1 0.8175, e2 0.8185 | e1 0.6073, e2 0.6057 | e1 0.8038 / **0.5948**, e2 0.8061 / 0.5851 | vs R1: e1 -0.0028 [-0.0062,+0.0004] / -0.0018 [-0.0078,+0.0044]; e2 -0.0018 [-0.0059,+0.0021] / -0.0034 [-0.0094,+0.0030]. vs F3: e1 +0.0005 / -0.0002, e2 +0.0015 / -0.0019 (all CIs cross 0). Plain e1 vs R1 plain: +0.0023 [-0.0027,+0.0067] / **+0.0095 [+0.0038,+0.0150]** | best fine-tune so far but inside noise on the chain; the plain 4-px gain at e1 is real but gone at e2 (checkpoint-to-checkpoint swing 0.01 at 4 px) and the chain does not pass it on |
| A5 | A5_warp4_rgbc (e1) | A4 + unfreeze the coarse RGB blocks (MobileNetV3 blocks 2-3), rgb lr multiplier 1 | stopped at 1350/2000 upd to free GPU memory for L1 | e1 0.8186 | e1 0.6013 | e1 0.8018 / 0.5820 | vs R1 -0.0017 [-0.0056,+0.0023] / -0.0078 [-0.0137,-0.0023]; vs F3 +0.0017 / -0.0063 | reject: unfreezing RGB hurts 4 px |
| A2b | A2b_base_c32 | base regime with a shorter BPTT chunk: terminate radius 2 px, endpoint loss weight 1, rollout chunk 32; g0031, 1000 upd | 1000 upd 25 min | 0.8183 | 0.6066 | 0.8022 / 0.5887 | -0.0020 [-0.0059,+0.0015] / -0.0026 [-0.0081,+0.0026] vs R1 | reject: plain base now stops 1.3 px short (median, was 2.1) but the base scatter is unchanged (distance median 6.71 vs 6.91 px; after EndFix 6.43, the same as R1) |
| L1c1 | L1_warp_6x2000 cycle 1 (`runs/L1_warp_6x2000/c1.pt`) | long run, cycle 1 of 6: fresh refreshed generation g0001 (aug seed 20261120) + A4 map warp/blur, 2000 upd, lr 3e-5 cosine to 5e-6 over 6 cycles | 2000 upd + generation, 50 min | 0.8163 | 0.6036 | 0.8008 / 0.5872 | ~ -0.004 / -0.0055 vs R1 | cycle 1 is in the same cluster; the run continues (cycles 2-6) |
| S1 | soup6 | uniform weight average of 6 tracers from the same init: published, F3, F4, A3 e2, A4 e1, A4 e2 | 0 (eval 568 s) | 0.8183 | 0.6066 | 0.8045 / 0.5882 | ~ -0.002 / -0.0025 vs R1 | reject: same cluster as every fine-tune |
| S2 | soup5ft | soup of the 5 fine-tunes (without the published weights) | 0 (eval 570 s) | 0.8183 | 0.6069 | 0.8048 / 0.5892 | ~ -0.002 / -0.002 vs R1 | best A_regime sum (1.4252) but not above R1 |

**Train/val map gap (key finding).** Plain decode of the published tracer on train crops: refreshed g0031 first 300
crops F1@8 0.952 / F1@4 0.897; the same crops with strong pixel degradation (downscale to 0.4, blur, JPEG, noise,
x3 colour jitter; `scripts/gen_degraded.py`, DEG_LEVEL 1) still 0.947 / 0.889; at DEG_LEVEL 1.5 (downscale to 0.1)
0.863 / 0.741. Val: 0.8015 / 0.5853. Hydra reproduces the train crops' annotations even from heavily degraded pixels,
so every part trained downstream of Hydra (tracer, rescore, EndFix) learns on maps that are far cleaner than val's;
only out-of-fold Hydra maps (k-fold Hydra) would give a val-like training regime. Centreline ridge offset from the GT
(`ridge_gt.py`, 400 crops): val median 2.75 px (58% > 2 px), train1000 1.5 px (35%).

**Selection bias of the reference.** Every fine-tune so far, whatever the change (F3, F4, A1, A3), loses 0.003-0.005
chain F1@8 against the published tracer while its plain decode equals or beats it. The stage-1 chain (thresholds,
feature sets, EndFix blend) was hill-climbed on val with the published tracer's candidates, so R1 carries some val
optimism that no other tracer gets. Fair tracer-vs-tracer comparisons are against F3 (0.8170 / 0.6076, same recipe,
unchanged loss).

### Round 1 reading

- Nothing in this direction beats the published tracer on the chain. Every fine-tune (refreshed, degraded,
  map-warped, seed-regime), the 3-tracer walk ensemble and both weight soups land at chain 0.8152-0.8186 /
  0.5997-0.6073, i.e. 0.002-0.005 below R1 at 8 px, while their plain decodes equal or beat R1's (0.8004-0.8061).
  The chain was tuned on val with the published tracer (selection bias), so the honest bar for a new tracer is F3.
  Against F3 the best runs (A4 map warp, soups) are +0.0005 to +0.0015 at 8 px and -0.002 to 0 at 4 px: noise.
- The seed-regime idea (A1: train the invalid head on duplicates and 0.1-0.2 peaks) is the wrong lever: duplicates
  are a pairwise property that the per-seed step-0 head cannot see, and the chain's pair NMS already handles them
  (only 103 of 523 chain FPs are duplicates).
- The geometry errors that limit F1@4 come from Hydra: on val its centreline ridge is 2.75 px from the GT (train
  1.5 px) and the walker follows the ridge (residual 0.9 px). Hydra reproduces train annotations even from heavily
  degraded pixels (plain F1@8 0.947 at DEG_LEVEL 1), so no train-crop data teaches the tracer or the chain what val
  maps look like.
- Most promising next step (needs Hydra work, D_hydra's area): **out-of-fold Hydra maps**, e.g. 2-4 Hydra models
  each trained on train minus one fold, used to make val-like training maps for the tracer (refreshed generations)
  and for fitting rescore/EndFix. Within this direction: L1 (long multi-cycle map-warp run, lr decaying to 5e-6)
  answers "longer + lower LR"; A2b (base regime) was neutral.

Running at the end of round 1 (collect next round):
- `L1_warp_6x2000`: `ftr.sh L1_warp_6x2000 6 2000 20261120 "--map-warp 4 --map-blur 1.0 --max-val-images 40
  --min-lr 5e-6"` (driver `scripts/refreshed_regime.py`; fresh hydra.pt generation per cycle, aug seed 20261120;
  ~1 h per cycle on the shared GPU, ~6-7 h total). Checkpoints `runs/L1_warp_6x2000/training/gNNNN/last.pt`; driver
  log `runs/L1_warp_6x2000/logs/driver.log`. Evaluate every cycle with `eval_regime.py --tracer ... --batch 8`.
