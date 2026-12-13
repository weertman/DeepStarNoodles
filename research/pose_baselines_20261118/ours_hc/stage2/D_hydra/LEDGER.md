# D_hydra ledger (stage 2, direction: improve Hydra's maps)

GPU0 (shared with another direction), CPUs 0-23 via taskset. Val only for selection; Hydra fine-tunes train on the
frozen train split (`stage2/splits`, no test index); all learned chain parts refit on train1000 by the evaluator.
Reference: stage 1 / published tracer + hydra.pt, chain val F1@8 0.8203, F1@4 0.6091 (plain 0.8015 / 0.5853).

Evaluator: `eval_d.py` = copy of `stage2/eval_tracer.py` with `--cache-val/--cache-train1000/--cache-tag` (explicit
Hydra-output caches, e.g. TTA) and outputs in `D_hydra/runs/`, `D_hydra/results.jsonl`. Non-published Hydra
checkpoints are cached by it into `D_hydra/caches/<sha8>/`.

## Round 1 (2026-11-20, 17:47 - ~21:15 PST)

### Failure analysis first (`diag_pairs.py runs/published_refit/val_preds.json`)

Val chain, 3,702 8-px matches split by matcher cost (mean symmetric chamfer):

| cost band | n | base err med (p75) | tip err med (p75) | lateral med | abs length err med |
|---|---|---|---|---|---|
| 0-2 | 1148 | 4.4 (6.5) | 2.2 (3.5) | 1.18 | 4.2 |
| 2-4 | 1601 | 6.9 (10.7) | 3.0 (5.4) | 2.40 | 6.4 |
| 4-6 | 638 | 9.7 (14.7) | 4.7 (12.0) | 4.37 | 10.3 |
| 6-8 | 315 | 10.9 (17.3) | 6.4 (20.1) | 6.20 | 13.6 |

In the 4-8 band (the arms F1@4 loses): 87% have a median lateral offset > 3 px, 51% a base error > 10 px, 32% a tip
error > 10 px; 58% of predictions are shorter than GT. So the 4-px loss is mostly the centreline position along the
whole arm plus the base end, not only the tips. Stage 1 measured |lateral| 2.38 px on val vs 1.37 px on train1000:
Hydra's val maps are noisier than train's (generalization gap), so variance reduction of the maps is the first lever.

### Experiments

**H1 TTA8: dihedral test-time augmentation of the published Hydra** (`tta_cache.py`, `caches/tta8/{val,train1000}`).
Hypothesis: val maps are noisy (lateral 2.4 px vs 1.4 on train); averaging Hydra's logits over the 8 dihedral
transforms (de-transformed; dx negated on x-flips, dy on y-flips, swapped on transpose; checked: per-channel
correlation with the identity pass 0.97-0.99 for dx/dy/progress) should cut that noise. Embedding channels are not
equivariant (correlation -0.9..+0.96 across transforms), so they come from the identity pass only. Cost: no
training; 8 Hydra passes per crop (cache build 1,478 crops in 6 min on the shared GPU0). Published tracer, chain refit
on train1000 TTA maps.
Result (`runs/pubtracer_tta8`): chain P8 0.8842 R8 0.7700 **F1@8 0.8232** (+0.0029, CI [-0.0028, +0.0088]),
P4 0.6714 R4 0.5847 **F1@4 0.6250** (+0.0159, CI [+0.0082, +0.0239], P(<=0) 0.001); F1@2 0.2717 (+0.017).
Plain decode 0.8091 (+0.0076, CI [+0.0008, +0.014]) / 0.6085 (+0.0232, CI [+0.0149, +0.0316]).
**Keep.** First result that clearly beats YOLO26s-pose at 4 px (0.5964).

**H2 TTA4 (flips only: identity, x, y, xy)** (`caches/tta4`, written in the same pass as TTA8). Result
(`runs/pubtracer_tta4`): chain P8 0.8820 R8 0.7725 **F1@8 0.8237**, P4 0.6628 R4 0.5805 **F1@4 0.6189**; plain
0.8087 / 0.5994. Same at 8 px as TTA8, 0.006 lower at 4 px: more averaging helps 4 px. TTA8 kept.

Diagnostic (`diag_ends.py` on TTA8): end errors are unbiased along the arm (base median +0.26 px, tip -0.44 px for
cost < 4; 52% distal / 43% beyond) and mostly ACROSS the arm at the base (|across| median 2.1 px for cost < 4,
5.3 px for 4-8). Noise, not a systematic offset, so sharper targets are unlikely to fix it; averaging is the lever.

**H3 Hydra head fine-tune with sharper targets (ftA_sharp)** (`hydra_ft.sh`, `hydra_runs/ftA_sharp`). From hydra.pt
(EMA weights), backbone frozen, FPN + heads trained, 3 epochs x 508 steps, batch 8, lr 3e-5 (warmup 100, cosine to
0.3x), EMA 0.995, published augmentation + degrade 0.4, embedding loss 0.5. Targets: arm-base sigma 1.5 -> 1.0, tip
sigma 2.0 -> 1.5, centreline radius 1.5 -> 1.0, base loss x2. Cost ~11 min/epoch on the shared GPU0.
Result epoch 2 with the published tracer, no TTA (`runs/ftA_e2_pubtracer`): chain P8 0.8744 R8 0.7671 F1@8 0.8173
(-0.0030), F1@4 0.6027 (-0.0064); plain 0.8030 (+0.0015) / 0.5893 (+0.0040). Same pattern as the stage-2 setup's
tracer fine-tunes: the plain decode gains a little, the chain loses. Likely cause: more training on train makes the
train1000 maps (where the chain's rescore/EndFix are fitted; train1000 8-px positive rate 0.958) even cleaner
relative to val. **Reject** (epoch 3 not evaluated yet).

**H4 multi-scale TTA: D4 at 512 px + D4 at 640 px** (`tta_cache.py --scales 1.0,1.25`, `caches/ms100_125`; the
640-px input is a bilinear upsample of the 512 crop, its logits are resized back to 512 with antialiasing; 16 passes,
cache build 15 min shared). Result (`runs/pubtracer_ms100_125`): chain P8 0.8841 R8 0.7678 **F1@8 0.8219**, P4 0.6781
R4 0.5888 **F1@4 0.6303**, F1@2 0.2742; plain 0.8136 / 0.6176. vs TTA8: +0.0053 @4 (CI [-0.0013, +0.0126]), -0.0014 @8
(CI [-0.0072, +0.0046]). vs published: +0.0016 @8, +0.0212 @4 (CI [+0.013, +0.030]). Plain decode gains more
(+0.0045 / +0.009 over TTA8). Best at 4 px so far; at 8 px a tie with TTA8.

**H5 D4 at 640 px only** (`caches/s125`, `runs/pubtracer_s125`): chain P8 0.8821 R8 0.7605 F1@8 0.8168, F1@4 0.6309;
the upsampled input localizes as well as the two-scale mix at 4 px but loses recall at 8 px. Reject alone; the
two-scale mix (H4) keeps both.

**H6 fit the chain on augmented-train TTA maps** (`scripts/gen_to_fitset.py`: the 1,000 train1000 crops taken from
the TTA refreshed generation g0032 = pixel flips/quarter turns/colour jitter, Hydra D4-TTA rerun; GT arms from the
npz, checked identical to arms_gt on unaugmented draws; `eval_d.py --fit-rows`). Hypothesis: train1000 maps are
memorized-clean, so the chain fitted on them mismatches val. Result (`runs/pubtracer_tta8_fitaug32`, val = TTA8):
chain 0.8251 / 0.6235 vs 0.8232 / 0.6250 (+0.0019 CI [-0.0008, +0.005]; -0.0015 CI [-0.0053, +0.0023]). Fit-set 8-px
positive rate 0.960 vs 0.958: augmented train crops are just as clean (Hydra memorized train under its own
augmentation), so this does not change the fit distribution. Noise; not kept.

**H4b selection grid for the two-scale TTA** (`runs/pubtracer_ms100_125_grid`, same refit): the thr x dup surface is
flat (sum F1@8+F1@4 1.445-1.453); thr 0.6 gives 0.8233/0.6281, the default 0.65/0.4 0.8219/0.6303, thr 0.75
0.8135/0.6355 (same P/R frontier). Keep the stage-1 defaults (no val-tuned threshold).

**H7 (not run) per-channel logit affine for TTA maps** (`scripts/affine_stats.py`, `eval_d.py --raw-affine`):
TTA shrinks the logit spread (train1000 std: base 1.31 -> 1.12, tip 1.79 -> 1.52; val tip p99.9 sigmoid 0.44 ->
0.38). An affine around the channel mean was written but not run: the mean is dominated by background, so it would
shift the support 0.5 boundary by ~+0.7 logits. Fine-tuning the tracer on TTA maps (H9) is the principled fix.

**H8 two-Hydra ensemble.** Found a second Hydra trained on the frozen split with the same recipe (seed 2,
foundation init, 194 epochs, config train_index_sha256 cd8c6f9e = frozen train; not published):
`RUNS/noodle_final_20261026/inputs_seed2_cloud_timing_v1/parent_provenance/seed2/hydra_last.pt` (sha 3628009e).
Ensemble = mean of the two Hydras' TTA geometry logits; x and embeddings from the published Hydra (the tracer's
embedding space) (`scripts/combine_caches.py`).

**H4c three-scale TTA: D4 at 512, 640 and 768 px** (`caches/ms100_125_150`, 24 passes, cache 30 min shared).
Result (`runs/pubtracer_ms100_125_150`): chain P8 0.8852 R8 0.7663 **F1@8 0.8215**, P4 0.6853 R4 0.5932 **F1@4
0.6359**, F1@2 0.2751; plain 0.8105 / 0.6220. Upscaled views keep improving 4 px; 8 px flat (~0.822).
Seed-2 TTA8 caches: `caches/seed2_tta8` (6 min shared). Ensemble caches: `caches/ens2_tta8`.
Result (`runs/pubtracer_ens2_tta8`, published tracer, chain refit on ensemble train1000 maps): chain P8 0.8942 R8
0.7746 **F1@8 0.8301** (+0.0098 vs published, CI [+0.0038, +0.0163], P(<=0) 0.000; +0.0069 vs TTA8, CI [+0.002,
+0.0126]), P4 0.6776 R4 0.5870 **F1@4 0.6290** (+0.0199, CI [+0.011, +0.029]; +0.004 vs TTA8). Plain 0.8172 / 0.6146.
**Keep: first clear 8-px gain of stage 2.** Precision rises (0.876 -> 0.894) at equal recall: the two Hydras' errors
(false arms) are partly independent. Caveat: uses an unpublished Hydra (would need releasing).

**H9 two-Hydra ensemble + two-scale TTA** (`caches/ens2_ms100_125` = 0.5 seed0 ms100_125 + 0.25 seed2 TTA8 + 0.25
seed2 D4@640; `runs/pubtracer_ens2_ms100_125`): chain P8 0.8866 R8 0.7703 **F1@8 0.8243**, P4 0.6830 R4 0.5934
**F1@4 0.6351**; plain 0.8150 / 0.6277. vs ens2_tta8: -0.0058 @8 (CI [-0.0107, -0.001]), +0.0061 @4 (CI [+0.0003,
+0.0126]). The upsampled views trade 8-px precision (false arms) for 4-px geometry, as for the single Hydra.

**H10 detection from ens2_tta8, geometry from ens2_ms100_125** (`fuse_geom.py`: each final ens2_tta8 arm replaced
by the closest final ens2_ms arm when their chamfer cost < tau; no learned part; tau 2/3/4/6 px):
tau 2: 0.8283 / 0.6355 (3,925 of 4,159 arms replaced); tau 3: 0.8277 / 0.6362; tau 4: 0.8275 / 0.6366; tau 6:
0.8268 / 0.6359. vs published (tau 2): +0.0081 @8 (CI [+0.0017, +0.0149]), +0.0264 @4 (CI [+0.0183, +0.0351]).
Gets most of both, but needs two traces; tau is a val choice. Kept as an option, not the headline.

Disk cleanup 20:07 (disk at 94%): deleted my regenerable caches `caches/6ece9d9e` (ftA e2), `tta4`, `seed2_tta4`,
`ens2_ms100_125` (= combine of kept components) and `fitsets/g32tta_train1000/cache` (H6 rejected; rows.jsonl kept).

**H12 two-Hydra ensemble + three-scale TTA** (`caches/ens2_ms3` = 0.5 seed0 ms100_125_150 + 1/6 each seed2 TTA8,
D4@640, D4@768; `runs/pubtracer_ens2_ms3`): chain P8 0.8909 R8 0.7653 **F1@8 0.8233** (+0.003 vs published, CI
[-0.0039, +0.0102]), P4 0.6908 R4 0.5934 **F1@4 0.6384** (+0.0293, CI [+0.0195, +0.0393]); F1@2 0.2790; plain
0.8135 / 0.6303. Best 4 px so far; 8 px again lower than ens2_tta8.
Fusion (H10 recipe) detection ens2_tta8 + geometry ens2_ms3 (`runs/fuse/ens2tta8_geom_ens2ms3_t2.json`): tau 2
**0.8288 / 0.6362** (P8 0.8928 R8 0.7734; vs published +0.0085 CI [+0.0022, +0.0154], +0.0270 CI [+0.0183, +0.037]);
tau 3: 0.8261 / 0.6375.

**H13 two-Hydra ensemble without TTA** (`caches/ens2_plain`, 2 Hydra passes; `runs/pubtracer_ens2_plain`): chain
P8 0.8829 R8 0.7632 F1@8 0.8187 (-0.0016, CI [-0.0072, +0.0039]), F1@4 0.6154 (+0.0062, CI [-0.0012, +0.0137]); plain
0.8093 / 0.5982. The ensemble alone does little at 8 px; its 8-px gain shows only on top of TTA (H8).

### Summary of round 1 (val, chain refit on train1000 of the same maps; published tracer throughout)

| run | Hydra passes / crop | P8 | R8 | F1@8 | F1@4 | F1@2 |
|---|---|---|---|---|---|---|
| published (stage 1) | 1 | 0.8762 | 0.7711 | 0.8203 | 0.6091 | 0.2546 |
| TTA8 (H1) | 8 | 0.8842 | 0.7700 | 0.8232 | 0.6250 | 0.2717 |
| TTA 2 scales (H4) | 16 | 0.8841 | 0.7678 | 0.8219 | 0.6303 | 0.2742 |
| TTA 3 scales (H4c) | 24 | 0.8852 | 0.7663 | 0.8215 | 0.6359 | 0.2751 |
| 2 Hydras, no TTA (H13) | 2 | 0.8829 | 0.7632 | 0.8187 | 0.6154 | 0.2601 |
| **2 Hydras + TTA8 (H8)** | 16 | 0.8942 | 0.7746 | **0.8301** | 0.6290 | 0.2739 |
| 2 Hydras + TTA 3 scales (H12) | 48 | 0.8909 | 0.7653 | 0.8233 | **0.6384** | 0.2790 |
| **fusion H8 detection + H12 geometry, tau 2 (H10)** | 64 (2 traces) | 0.8928 | 0.7734 | 0.8288 | 0.6362 | 0.2759 |
| Hydra head fine-tune, sharper targets (H3) | 1 | 0.8744 | 0.7671 | 0.8173 | 0.6027 | 0.2534 |

YOLO26s-pose: 0.7993 / 0.5964. Best simple config: H8 (both CIs vs published exclude 0). Best overall: H10.

### Still running at the end of round 1

- **H11 tracer fine-tuned on TTA maps** (`tracer_runs/trtta_g32_1x2000`, log `logs/trtta_g32_1x2000.log`): published
  tracer + 2,000 updates (published refreshed recipe, `finetune_d.sh`, lr 3e-5, rollout 0.3, seed 20261120) on ONE
  refreshed generation whose Hydra maps are D4-TTA (`refresh_tta/cache/generations/g0032`, cycle 32, aug seed
  20261120, 17 min to generate; `scripts/generate_refreshed_tta.py`). Ran at 0.2-0.35 updates/s on the congested
  GPU0 (1,472/2,000 at 20:18). `watch_trtta.sh` (nohup, log `logs/watch_trtta.log`) evaluates `last.pt` on the
  ens2_tta8 and tta8 caches when it exits -> `runs/trtta_g32_1x2000_{ens2_tta8,tta8}`. Compare with H8 / H1. The
  stage-2 setup's non-TTA refreshed fine-tune lost ~0.003 @8 in the chain, so this has to beat that first.

### Next steps (round 2)

1. Read H11; if the TTA-trained tracer helps, train it on a generation whose maps are the 2-Hydra TTA ensemble.
2. The 8-px ceiling (~0.822 single Hydra, ~0.830 ensemble) is precision/recall of selection, not geometry; the
   upsampled views add false arms (P8 drops). Try weighting scales per channel: geometry channels (centreline,
   dx/dy, base/tip) from the multi-scale mean, support/seed-relevant channels from 512 px only, in one trace (no
   fusion).
3. Look for other frozen-split Hydras (seed 1: `RUNS/noodle_final_20261026/inputs_gpu1_hydra_s1_v1` names one;
   no checkpoint found locally); a third member is the cheapest further gain if it exists.
Cleanup 20:23: deleted caches s125, seed2_plain, ens2_plain (regenerable; results kept in runs/).

**H14 per-channel scale mix, one trace** (`scripts/mix_channels.py`): from the 2-Hydra caches, channels listed come
from ens2_tta8 (512 px only), all other geometry channels from ens2_ms3 (512/640/768 px). Hypothesis (from H9/H12:
upsampled views add false arms): support and tip (the seed and gating maps) at 512 px, geometry multi-scale.
- support + tip from 512 (`runs/pubtracer_mix_tta8ch0_9_ms3`): chain P8 0.8901 R8 0.7744 **F1@8 0.8282**, P4 0.6823
  R4 0.5936 **F1@4 0.6349**, F1@2 0.2773; plain 0.8154 / 0.6211. vs published +0.0079 (CI [+0.0016, +0.0145]) /
  +0.0258 (CI [+0.0173, +0.0346]); vs ens2_tta8 -0.0019 (CI [-0.0054, +0.0015]) / +0.0059 (CI [+0.0006, +0.011]).
- support + centreline + base + tip from 512 (`runs/pubtracer_mix_tta8ch0_1_8_9_ms3`): 0.8267 / 0.6341.
**Keep the first as the round-1 best**: one trace, no val-tuned tolerance, both CIs vs published exclude 0, and it
matches the two-trace fusion H10 (0.8288 / 0.6362) within noise.

Round-1 summary table addendum: **H14 2 Hydras, support+tip at 512 px, other channels 3 scales (one trace)**:
P8 0.8901 R8 0.7744 **F1@8 0.8282**, **F1@4 0.6349**, F1@2 0.2773 -> round-1 best (`best.json`).

**H15 the H14 channel mix with the published Hydra only** (`caches/mix1_tta8ch0_9_ms3`, `runs/pubtracer_mix1_tta8ch0_9_ms3`):
chain P8 0.8800 R8 0.7698 F1@8 0.8212, F1@4 0.6308; plain 0.8122 / 0.6167. No better than the plain 3-scale TTA
(0.8215 / 0.6359): the channel mix helps only inside the ensemble, so read differences of ~0.003-0.005 between the
ensemble variants as noise. Robust round-1 conclusions: (a) dihedral + multi-scale TTA of Hydra gives +0.015 to
+0.027 at 4 px with the published weights; (b) adding the seed-2 Hydra on top of TTA gives about +0.007-0.010 at
8 px (P8 0.876 -> 0.89); 8 px does not move with TTA alone.

**H11 result (finished 20:47; evaluated by `watch_trtta.sh`).** Tracer fine-tuned 2,000 updates on the TTA refreshed
generation g0032 (cost: 17 min generation + 2 h 22 min training on the congested GPU0; in-trainer val F1 0.799 on the
fixed non-TTA val cache):
- on ens2_tta8 maps (`runs/trtta_g32_1x2000_ens2_tta8`): chain P8 0.8940 R8 0.7692 F1@8 0.8269 / F1@4 0.6294; plain
  0.8106 / 0.6121. vs the published tracer on the same maps: -0.0032 @8 (CI [-0.0074, +0.0005]), +0.0004 @4.
- on tta8 maps (`runs/trtta_g32_1x2000_tta8`): 0.8234 / 0.6242 (published tracer 0.8232 / 0.6250).
**Reject**: the same -0.003 @8 chain loss as the setup's non-TTA refreshed fine-tune, and no 4-px gain; the
published tracer already works on TTA maps. Nothing is left running at the end of round 1.

### Next steps (updated end of round 1, replaces the list above)

1. A third frozen-split Hydra is the cheapest further 8-px gain if one exists (seed 1 is named in
   `RUNS/noodle_final_20261026/inputs_gpu1_hydra_s1_v1*` but no checkpoint was found locally).
2. Short Hydra fine-tunes for ensemble diversity (e.g. heads + FPN from hydra.pt with another seed) are unlikely to
   add independent errors; H3 showed that more training on train hurts the train1000-fitted chain.
3. Tracer fine-tuning on TTA maps does not help (H11); leave the tracer published.
4. Inference cost of the best config: 48 Hydra passes per crop (2 Hydras x 8 transforms x 3 scales). The
   cheaper ens2_tta8 (16 passes) gives 0.8301 / 0.6290; published-Hydra-only TTA8 (8 passes) 0.8232 / 0.6250.

## Round 2 (2026-11-20, 20:56 - ~00:30 PST)

Disk cleanup 20:58: deleted caches `mix1_tta8ch0_9_ms3`, `mix_tta8ch0_1_8_9_ms3`, `ms100_125` (rejected / superseded;
results kept in runs/).

**Third frozen-split Hydra found.** Seed 1, same recipe, 194 epochs, config train_index_sha256 cd8c6f9e (frozen train):
`RUNS/noodle_final_20261026/inputs_consumers_seed1_prepare_v1/results/stages/hydra_seed1/attempt_001/hydra/full10ch_20261028_122247/last.pt`
(sha e6de6948; identical copy under paper/.../runpod/artifacts/gpu1_hydra_s1_v1). Also found: per-10-epoch snapshots
of the seed-0 (published, sha aa056f93 = last.pt) and seed-2 runs under
`RUNS/noodle_final_20261026/inputs_node1_seed2_continuation_v1/results/stages/hydra_seed{0,2}/...`. Rejected source:
`RUNS/g10_clean_ancestry/out/hydra_run/last.pt` was trained on a pre-freeze split (train sha 19cd111c) whose index is not
available locally, so its overlap with val/test cannot be checked; not used.

### Failure analysis of the round-1 best (`diag_fnfp.py`, `diag_oracle.py`)

`runs/pubtracer_mix_tta8ch0_9_ms3`: 1,083 FN at 8 px. Best cost of ANY tracer candidate for the missed GT: <= 8 px
34.7% (selection lost it; in 64% of those a final pred 8-16 px off was kept instead: wrong duplicate / EndFix moved
it), 8-12 px 27.8%, 12-16 px 15.5%, none within 16 px 22.0%. FN are short (median 79 px vs 104 px for all GT; 20% are
< 40 px vs 7% of all GT). 459 FP: 56% lie within 12 px of a GT (near misses), 7.6% > 30 px from any GT.
Candidate-pool oracle (GT with any candidate within 8 px): published 0.8625 (14.3 candidates / crop), TTA8 0.8529
(12.9), ens3 TTA8 0.8490 (12.2). **Averaging smooths tip peaks, so the WIDE trace seeds fewer arms**: TTA and
ensembling cost candidate recall that the selection then cannot recover.

### Experiments

**H16 three-Hydra ensemble, TTA8** (`caches/seed1_tta8`, `caches/ens3_tta8` = equal-weight mean of seed 0/2/1 D4 logits
at 512 px, x + embeddings from the published Hydra; `runs/pubtracer_ens3_tta8`; 24 passes/crop): chain P8 0.8962 R8
0.7717 **F1@8 0.8293**, P4 0.6858 R4 0.5905 **F1@4 0.6346**, F1@2 0.2760; plain 0.8201 / 0.6207. vs ens2_tta8:
-0.0008 @8 (CI [-0.0046, +0.0032]), **+0.0056 @4 (CI [+0.0006, +0.0114])**.

**H17 three-Hydra ensemble, 3-scale TTA** (`caches/seed1_s125`, `seed1_s150`; `caches/ens3_ms3` = 1/3 seed0 ms3 + 1/9
each of seed2/seed1 D4 at 512/640/768; `runs/pubtracer_ens3_ms3`; 72 passes): chain P8 0.8946 R8 0.7669 **F1@8
0.8258**, P4 0.6946 R4 0.5955 **F1@4 0.6412** (best 4 px; vs published +0.0321 CI [+0.0216, +0.0429]; 8 px +0.0055
CI [-0.0013, +0.0127]), F1@2 0.2824; plain 0.8166 / 0.6290.

**H18 H14 channel mix with three Hydras** (`caches/mix3_tta8ch0_9_ms3`: support + tip from ens3_tta8, other geometry
from ens3_ms3; `runs/pubtracer_mix3_tta8ch0_9_ms3`): chain P8 0.8958 R8 0.7736 **F1@8 0.8302**, P4 0.6848 R4 0.5913
**F1@4 0.6346**, F1@2 0.2814; plain 0.8187 / 0.6251. vs published +0.0099 (CI [+0.0035, +0.0167]) / +0.0255 (CI
[+0.0163, +0.0351]); vs round-1 best (2-Hydra mix) +0.0020 (CI [-0.0024, +0.0065]) / -0.0003 (noise).

**H19 restore the seed pool on ens3_tta8.** (a) tip channel = elementwise max over the three members' D4 tip logits
(`scripts/chan_max.py`, `caches/ens3_tta8_tipmax`; `runs/pubtracer_ens3_tta8_tipmax`): oracle@8 0.849 -> **0.879**
(15.5 candidates/crop) but chain only 0.8311 / 0.6327 (P8 0.8984 R8 0.7732), plain 0.8172 / 0.6107. (b) WIDE
tip_threshold 0.1 -> 0.05 (`runs/pubtracer_ens3_tta8_tip005`): oracle@8 0.866, chain 0.8304 / 0.6344. Both are
within noise of ens3_tta8 (0.8293 / 0.6346): **the extra candidates are ones the learned rescorer rejects**; the
binding constraint is selection, not the seed pool.

Disk cleanup 22:10: deleted ens3_tta8_tipmax (H19a rejected) and the scale components seed{1,2}_s{125,150} (their
combinations ens2_ms3 / ens3_ms3 / mix caches are kept; rebuild with tta_cache.py --scales 1.25 / 1.5 if needed).

**H20 candidate union** (`eval_d2.py --extra-cands`: the WIDE trace is also run on extra caches, their geometry with the
main cache's x + embeddings, and the candidates are pooled before the learned rescoring / NMS; features and EndFix
from the main maps). mix3 + published single-pass maps (`runs/union_mix3_plus_pubplain`, cost: 2 traces, 21 min on
the congested GPU0): chain P8 0.8860 R8 0.7769 F1@8 0.8279 / F1@4 0.6328 vs mix3 0.8302 / 0.6346. More candidates,
lower precision, no gain. Same conclusion as H19.

**H21 fit the chain on noisier train maps** (val WIDE-candidate positive rate (`diag_pos.py`): published 0.754 @8 /
0.475 @4, ens3_tta8 0.817 / 0.560; train1000 fit set 0.938 / 0.814 and 0.965 / 0.868: the rescorer and EndFix are fitted
on far cleaner candidates than val's). Fit set = train1000 geometry from the three Hydras' EPOCH-40 snapshots (D4 TTA,
equal mean; x + embeddings from the published Hydra; `caches/fit_e40`; same frozen-split runs, train crops only),
val = ens3_tta8. Fit pos8 0.829 / pos4 0.620, close to val's. Result (`runs/pubtracer_ens3_tta8_fite40`): chain P8
0.9040 R8 0.7628 F1@8 0.8274, F1@4 0.6286 vs ens3_tta8 0.8293 / 0.6346: precision up, recall down at the default
thr 0.65 (scores are less confident when fitted on noisier data). Grid run to compare the P/R frontier:
`runs/pubtracer_ens3_tta8_fite40_grid` (pending).

**H22 add a snapshot member: seed-0 epoch 120** (rel. weight distance to the final Hydra 1.7%; epoch 190: 0.05%).
`caches/s0e120_tta8`, `caches/ens4e120_tta8` = equal mean of seed0/seed2/seed1 final + seed0 epoch 120, D4 at 512
(`runs/pubtracer_ens4e120_tta8`): chain P8 0.8986 R8 0.7738 **F1@8 0.8316**, P4 0.6880 R4 0.5924 **F1@4 0.6366**,
F1@2 0.2805; plain 0.8217 / 0.6217. vs ens3_tta8 +0.0022 (CI [-0.0012, +0.0056]) / +0.0020 (CI [-0.0022, +0.0062]).
Running: seed-2 and seed-1 epoch-120 snapshots -> `ens6e120_tta8` (`run_e120.sh`, log `logs/eval_ens6e120.log`).

**H20b** union ens3_tta8 + the three members' own D4 maps (`runs/union_ens3_plus_members`, 4 traces, 33 min): chain P8
0.8832 R8 0.7828 F1@8 0.8299 / F1@4 0.6279 (ens3_tta8 0.8293 / 0.6346). Recall up 0.011, precision down 0.013; 4 px
worse. Reject the candidate union.

H21 grid (`runs/pubtracer_ens3_tta8_fite40_grid`, thr 0.55-0.75 x dup 0.3-0.5): F1@8 0.8213-0.8281, F1@4 0.6245-0.6329;
the frontier is no better than ens3_tta8 at the default (0.8293 / 0.6346). **Reject**: a fit set with val-like noise
(from early snapshots) does not improve selection. Cache fit_e40 deleted.

**H23 six members: + seed-2 and seed-1 epoch-120 snapshots** (`caches/s{2,1}e120_tta8`, `caches/ens6e120_tta8` = equal
mean of 3 final + 3 epoch-120 Hydras, D4 at 512, 48 passes; `runs/pubtracer_ens6e120_tta8`): chain P8 0.8984 R8 0.7736
F1@8 0.8313, F1@4 0.6339; plain 0.8211 / 0.6223. Same as ens4e120 (0.8316 / 0.6366): snapshot members saturate.
**H24 mix6** (support + tip from ens6e120_tta8, other geometry from ens3_ms3; `runs/pubtracer_mix6_tta8ch0_9_ms3`):
chain P8 0.8965 R8 0.7725 F1@8 0.8299, P4 0.6899 R4 0.5945 F1@4 0.6386; plain 0.8178 / 0.6246.

**H25 logit temperature for the ensemble** (`affine_ens4_scale.json`: per-channel pure scale about 0 = train1000 std
ratio published-single / ens4e120 (support 1.03, centreline 1.08, landmarks 0.90-0.94, base 1.19, tip 1.28; dx/dy/progress
untouched); `eval_d.py --raw-affine`, `runs/pubtracer_ens4e120_tta8_temp`): chain 0.8311 / 0.6360 vs 0.8316 / 0.6366.
No effect (the chain is refitted on the same maps). Reject.

**H26 a fourth scale: D4 at 896 px** (`caches/s175`, published Hydra, 8 passes at 896 px, 10 min).
(a) published Hydra 4 scales (`caches/ms4` = 0.75 ms100_125_150 + 0.25 s175, 32 passes; `runs/pubtracer_ms4`): chain
P8 0.8938 R8 0.7594 F1@8 0.8212, F1@4 0.6369; plain 0.8087 / 0.6216 vs 3 scales 0.8215 / 0.6359. (b) support + tip
from ens4e120_tta8, other geometry from ens3_ms3 + 1/12 s175 (`runs/pubtracer_mix4_tta8ch0_9_ms4`): 0.8296 / 0.6362.
The scale axis is saturated at 3 scales. Reject.

Disk cleanup 23:37: deleted ms4, mix4_tta8ch0_9_ms4, s175, ens6e120_tta8, s{2,1}e120_tta8, ens2_tta8 (all rejected or
cheap CPU combinations of kept member caches; results kept in runs/). Kept: tta8, seed2_tta8, seed1_tta8, s0e120_tta8,
ms100_125_150, ens3_tta8, ens4e120_tta8, ens2_ms3, ens3_ms3, mix_tta8ch0_9_ms3, mix3_tta8ch0_9_ms3, mix6_tta8ch0_9_ms3.

### Summary of round 2 (val; published tracer; chain refitted on train1000 maps of the same configuration)

| run | Hydra passes / crop | P8 | R8 | F1@8 | F1@4 | F1@2 |
|---|---|---|---|---|---|---|
| published (stage 1) | 1 | 0.8762 | 0.7711 | 0.8203 | 0.6091 | 0.2546 |
| round-1 best: 2 Hydras, mix (H14) | 48 | 0.8901 | 0.7744 | 0.8282 | 0.6349 | 0.2773 |
| 3 Hydras, D4 (H16) | 24 | 0.8962 | 0.7717 | 0.8293 | 0.6346 | 0.2760 |
| 3 Hydras, D4 x 3 scales (H17) | 72 | 0.8946 | 0.7669 | 0.8258 | **0.6412** | 0.2824 |
| 3 Hydras, mix (H18) | 72 | 0.8958 | 0.7736 | 0.8302 | 0.6346 | 0.2814 |
| **3 Hydras + seed-0 epoch-120 snapshot, D4 (H22)** | 32 | **0.8986** | 0.7738 | **0.8316** | 0.6366 | 0.2805 |
| 6 members (3 final + 3 epoch-120), D4 (H23) | 48 | 0.8984 | 0.7736 | 0.8313 | 0.6339 | 0.2818 |
| mix6 (H24) | 96 | 0.8965 | 0.7725 | 0.8299 | 0.6386 | 0.2804 |
| rejected: tip-max seeds (H19a), tip thr 0.05 (H19b), candidate union (H20), noisy fit set (H21), temperature (H25), 896-px scale (H26) | | | | 0.827-0.831 | 0.628-0.637 | |

**Round-2 best: H22 `pubtracer_ens4e120_tta8`, 0.8316 / 0.6366** (vs published +0.0113 CI [+0.0055, +0.0177], +0.0275
CI [+0.018, +0.0377]; vs round-1 best +0.0033 CI [-0.0006, +0.0079], +0.0017 CI [-0.0053, +0.0086]). `best.json`
updated (round-1 version in `best_round1.json`). YOLO26s-pose: 0.7993 / 0.5964.

Conclusions of round 2:
1. The third final Hydra (seed 1) and snapshots add at most +0.002-0.006 over two Hydras; members beyond 4 add nothing.
   Scales beyond 3 add nothing. The map-averaging axis is saturated at about 0.831 / 0.637-0.641.
2. Averaging costs candidate recall (oracle@8 0.8625 -> 0.849), but restoring it (tip max, lower threshold, candidate
   union: oracle up to 0.879) does not raise F1: the learned rescoring rejects the extra candidates. Selection is the
   binding constraint: 35% of the remaining FN had a candidate within 8 px, and in 64% of those a worse duplicate
   (8-16 px off) was kept.
3. The train1000 fit set is much cleaner than val (WIDE-candidate pos8 0.96 vs 0.82); a fit set with val-like noise
   from epoch-40 snapshots did not move the P/R frontier either (H21).

### Next steps (round 3)

1. Selection of the right duplicate is where the remaining 8-px errors are; that is the chain (stage-1 rescoring /
   pair NMS / EndFix), not Hydra's maps. From the Hydra side, the one untested lever is per-candidate ensemble
   disagreement (std over members of support / centreline / tip along each candidate) as rescoring features, but its
   train1000 distribution will be compressed (memorized maps), so expect little.
2. Inference cost: the best config needs 32 Hydra passes per crop; ens3_tta8 (24 passes) is within noise; the
   published-weights-only TTA8 (8 passes) gives 0.8232 / 0.6250.
3. Unless round 3 finds a selection-side gain, report H22 (8 px) / H17 (4 px) as the D_hydra result; status near
   plateau (round 2 gained +0.0015 @8 and +0.0028 @4 over round 1's best values at each tolerance).
Nothing is left running at the end of round 2.

## Round 3 (2026-11-20 23:37 - 2026-11-21 ~03:00 PST)

Nothing was left running from round 2. GPU0 shared with another direction (11.7-12 GB x 1-2 jobs).

**H27 ensemble-disagreement rescoring features** (`eval_d3.py` = eval_d.py + `--members` + `--dump`; 18 features per
WIDE candidate from the 4 member D4 maps (tta8, seed2_tta8, seed1_tta8, s0e120_tta8): std over members of support /
centreline along the polyline, min over members of their means, direction alignment min/std, tip/base window min/std,
member tip/base peak offset + spread in a 9x9 window, member centreline-ridge lateral offset |mean| / std / max,
centreline p10). Main maps ens4e120_tta8, published tracer, chain refit on train1000 with the extra columns
(`runs/H27_ens4e120_memfeat`, 505 s): chain P8 0.8987 R8 0.7707 **F1@8 0.8298**, P4 0.6898 R4 0.5915 **F1@4 0.6369**;
grid best 0.8324 (thr 0.55 dup 0.3) / 0.6413 (thr 0.75). vs ens4e120 0.8316 / 0.6366: noise. Offline (`diag_dump.py`
on `runs/H27_ens4e120_memfeat/dump.pkl`): HistGB fitted on train1000 has val AUC8 0.866 without / 0.8635 with the
member features, AUC4 0.8419 / 0.8418. Single-feature AUCs shift between train and val (m_cen_minmean 0.902 train vs
0.788 val; disagreement medians 1.3-3x larger on val) but add nothing beyond the existing map features. **Reject.**
Ensemble disagreement does not carry selection information the chain lacks. (B_heads E3 already showed that more
train candidates, 4-8x, do not help either.)

**H28 geometry averaging across final outputs** (`fuse_avg.py`: detection from ens4e120_tta8; each final arm replaced
by the pointwise mean (64 points by normalised arclength) of itself and the closest final arm of other runs with chamfer
< tau; CPU, seconds; `runs/fuse3/`): + ens3_ms3, tau 3: 0.8300 / 0.6397; tau 5: 0.8293 / 0.6413; + ens3_ms3 + mix6,
tau 4: 0.8295 / 0.6413; + 6 runs, tau 4: 0.8309 / 0.6404. Gives the 4-px value of ens3_ms3 (0.6412) at about -0.002
at 8 px; nothing beyond either component. The configs' geometry errors are too correlated (same Hydras). **Reject.**

**Recall diagnostic** (`diag_recall.py runs/pubtracer_ens4e120_tta8 caches/ens4e120_tta8/val`, 4,801 GT arms): 4,095
have a WIDE candidate within 8 px (oracle 0.853), 467 have one at 8-16 px, 239 none within 16 px. For the 239: ensemble
tip probability at the GT tip median 0.013 (86% < 0.1, the seed threshold), support along the GT median 0.49 (51%
< 0.5), length median 61 px. For 8-16 px: tip median 0.19 (43% < 0.1). So the untraced arms are arms Hydra does not
see at all (no tip peak, half-missing support), mostly short ones; no decoding change reaches them, and a Hydra fine-tune
on train will not generalise this to val (H3).

**H29 translation x D4 TTA** (`tta_cache2.py --shifts 0:0,2:2,-8:12,13:-6`, published Hydra, 32 passes at 512 px,
replicate-padded shifts undone on the output; `caches/sh4_tta8`, 18 min build for val + train1000 on the shared GPU;
`runs/pubtracer_sh4_tta8`). Hypothesis: shifting the sampling grid (stride-4 and stride-32 phases) averages aliasing in
the centreline position, a 4-px gain like the 3-scale TTA's without the extra false arms of upsampled views. Result:
chain P8 0.8838 R8 0.7696 **F1@8 0.8228**, **F1@4 0.6261**; plain 0.8136 / 0.6130. vs tta8 (0.8232 / 0.6250):
-0.0004 (CI [-0.0040, +0.0028]) / +0.0013 (CI [-0.0038, +0.0065]). The plain decode gains +0.0045 at both tolerances,
the chain nothing. **Reject**; the seed-2 shift cache started in parallel was stopped and both caches deleted.

**H31 sharper-target Hydra (H3 ftA epoch 2) with the chain fitted on the published Hydra's train1000 maps.** Hypothesis:
H3 failed because its own train1000 maps are even cleaner; decoupling the fit set might keep its slightly better val
geometry (plain +0.004 at 4 px). val = ftA e2 D4 TTA (`caches/ftAe2_tta8/val`), fit = `caches/tta8/train1000`
(`runs/H31_ftAe2_tta8_fitpub`): chain P8 0.9033 R8 0.7473 **F1@8 0.8180**, **F1@4 0.6272**; plain 0.8095 / 0.6121.
vs tta8: -0.0052 (CI [-0.0099, -0.0014]) / +0.0021 (CI [-0.0033, +0.0064]). The sharper maps' lower tip/base
probabilities are miscalibrated for the published-map rescorer (precision up, recall down 0.023). **Reject.**

**H32 end diagnostics on the best config** (`diag_basepk.py`, `diag_basestraight.py`, final ens4e120 arms, 8-px
matches): base error median 6.27 px after EndFix (tip 2.90). Snapping the base to the nearest ensemble base-map peak
within 3/5/8 px makes it worse (6.42 / 6.62 / 6.89 px); same for the tip. Straightening the proximal segment (line
fitted to arclength 8-30 ... 20-60 px, extrapolated to the base) lowers F1@4 monotonically (0.6341 ... 0.6138). The
ensemble maps do not locate the annotated base better than the trace + EndFix. **Reject** (no chain run needed).

H27 bootstrap vs ens4e120: -0.0018 (CI [-0.0044, +0.0005]) / +0.0003 (CI [-0.0023, +0.0028]).

Disk cleanup 00:37: deleted caches sh4_tta8, ftAe2_tta8 (rejected).

**H33 chain ensemble: average the learned arm scores across configurations** (`score_avg.py`, CPU, seconds: main pool =
ens4e120_tta8 WIDE candidates; each score averaged with the closest candidate's score (chamfer < 3 px) in the pools of
ens3_tta8, ens6e120_tta8, mix6, ens3_ms3, mix3; same NMS, no EndFix). Reproduction of the main run without EndFix
0.8295 / 0.6319; averaged scores 0.8281 / 0.6330. The configurations' rescorers make the same mistakes. **Reject.**

### Summary of round 3 (val; published tracer; chain refitted on train1000 maps)

| run | P8 | R8 | F1@8 | F1@4 | verdict |
|---|---|---|---|---|---|
| round-2 best ens4e120_tta8 (H22) | 0.8986 | 0.7738 | **0.8316** | 0.6366 | still best at 8 px |
| round-2 ens3_ms3 (H17) | 0.8946 | 0.7669 | 0.8258 | **0.6412** | still best at 4 px |
| H27 + ensemble-disagreement rescoring features | 0.8987 | 0.7707 | 0.8298 | 0.6369 | noise |
| H28 geometry averaging ens4e120 + ens3_ms3 (tau 5) | 0.8962 | 0.7717 | 0.8293 | 0.6413 | noise |
| H29 shift x D4 TTA, published Hydra (vs tta8 0.8232 / 0.6250) | 0.8838 | 0.7696 | 0.8228 | 0.6261 | noise |
| H31 sharper-target Hydra, chain fitted on published maps (vs tta8) | 0.9033 | 0.7473 | 0.8180 | 0.6272 | worse at 8 px |
| H33 score averaging over 6 configs (no EndFix; reference 0.8295 / 0.6319) | 0.8944 | 0.7709 | 0.8281 | 0.6330 | noise |

Round 3 gained nothing at either tolerance (best stays 0.8316 / 0.6412; round 2 gained +0.0015 / +0.0028). The D_hydra
direction is at a plateau:
1. Map averaging is saturated over members (4+), transforms (D4; shifts add nothing) and scales (3).
2. The chain cannot use more information from the ensemble (H27: val AUC unchanged at 0.866), and B_heads E3 / H21
   showed that neither more train candidates nor val-like-noise fit sets move selection.
3. Fine-tuning Hydra on train (H3, H31) improves the plain decode slightly but costs the train1000-fitted chain, with
   or without decoupling the fit maps.
4. The missing recall is arms Hydra does not see (239 GT arms with no candidate within 16 px: tip probability median
   0.013, support 0.49); only a Hydra that generalises better would reach them, i.e. a new training run (about 24 h
   per seed with the published recipe), outside a round's budget. Independent seeds were the only member type that
   helped; snapshots saturate.
Nothing is left running at the end of round 3. best.json is unchanged (round 2's H22, with H17 as the 4-px option).
