# Recall lens: ledger

Val only (478 crops, 4,801 GT arms) for selection. Everything learned is fitted on train1000. No test file opened.
Hydra and the GRU tracer weights are frozen and unchanged.

References on val: published decode F1@8 0.8015 (P 0.820, R 0.784), F1@4 0.5853. YOLO26s-pose F1@8 0.799, F1@4 0.596.

## Method of investigation

`sup.py` runs the published tracer once from a superset of seeds (every 3x3 tip-map maximum >= 0.02, about 10,700 walkers on val). It never rejects at step 0 and records each walker's full path and its per-step state probabilities. Walkers do not interact (the model is in eval mode), so any setting that selects seeds, changes the invalid-seed threshold, forces earlier lost/base stops, emits lost walks, or changes dedup can be replayed exactly offline (`emu.py`). The replay of the published setting gives exactly F1@8 0.8015 / F1@4 0.5853 (E00), and the final decoder run through a real rollout matches the replay to 4 decimals.

## Where the 1,038 missed GT arms are (published decode, 8 px; `diag.py`, `diag_missed_val.json`)

| Category | n | Median GT length | Notes |
|---|---|---|---|
| No walker in the superset matches, and no tip peak >= 0.2 near the GT tip | 337 | 67 px | Hydra sees no tip: median tip heat 0.02, median support at the GT tip 0.01. Short arms near the disc, mostly StarSeg crops. Nothing the decoder can seed from. |
| A walker from a tip peak >= 0.2 exists, but it does not match | 198 | 112 px | Near misses (best cost 8–12 px): wrong path or offset, not truncation |
| A walker matches, but its seed is below the tip threshold 0.2 | 233 | 66 px | Median step-0 p_invalid is 0.81, so lowering the tip threshold alone also needs the invalid gate opened |
| A walker matches, but it is rejected by invalid_seed_threshold 0.6 | 152 | 63 px | Median p_invalid 0.76 |
| A prediction lies within 8 px, but it was assigned to a neighbouring GT arm | 86 | 96 px | Packed arms. 146 GT pairs in val are within 8 px chamfer of each other. |
| Removed by NMS (18) or by dedup/other (14) | 32 | | |
| Walk lost | 0 | | Lost stops are rare; the lost threshold and emit_lost do nothing |

So 385 misses have a correct walk available. The published gates (tip 0.2, p_invalid 0.6) reject them together with many false seeds, and no single threshold separates the two (E01–E06 are flat: F1@8 between 0.79 and 0.804).

## Experiments

| # | Idea | Change | P@8 | R@8 | F1@8 | P@4 | R@4 | F1@4 | Decision |
|---|---|---|---|---|---|---|---|---|---|
| E00 | Baseline, replayed | published | 0.820 | 0.784 | 0.8015 | 0.599 | 0.572 | 0.5853 | reference |
| E01 | invalid_seed_threshold | 0.5 / 0.55 / 0.65 / 0.7 / 0.8 / 0.9 / off | 0.836→0.764 | 0.773→0.820 | 0.8032 / 0.8030 / 0.8011 / 0.8002 / 0.7968 / 0.7928 / 0.7906 | | | 0.589→0.567 | flat trade-off; the recall ceiling for tip >= 0.2 seeds is 0.82 |
| E02 | tip_threshold | 0.1 / 0.15 / 0.25 / 0.3 | | | 0.7984 / 0.8009 / 0.8028 / 0.8041 | | | 0.581 / 0.584 / 0.587 / 0.590 | flat; a higher threshold is a precision move |
| E03 | tip_nms_radius | 2 / 3 / 5 / 6 | | | 0.8006 / 0.8006 / 0.8023 / 0.8019 | | | | flat |
| E04 | support_gated_peaks | on | 0.825 | 0.781 | 0.8024 | | | 0.5871 | flat |
| E05/06 | lost_state_threshold 0.3–0.5; emit_lost | | | | 0.8016 / 0.8015 / 0.8012 | | | | no effect |
| E07 | Learned arm scorer p8 (HGB, train1000) instead of the tip and invalid gates. Pool: tip >= 0.05, NMS 4, no step-0 rejection, lost walks kept | p8 >= 0.85 / 0.9, published dedup | 0.814 / 0.834 | 0.793 / 0.779 | 0.8033 / 0.8055 | 0.593 / 0.612 | | 0.5851 / 0.5910 | the scorer's val AUC is 0.867 vs 0.818 for p_invalid. It is train-calibrated: 92% of train candidates are positive vs 72% on val, so the best tau is high |
| E08 | + greedy chamfer NMS at 8 px | p8 >= 0.9 | 0.877 | 0.764 | 0.8162 | 0.644 | 0.561 | 0.5998 | F1 up, but the NMS also removes real neighbours |
| E08b | The same NMS on the published decode | | 0.853 | 0.769 | 0.8088 | | | 0.5917 | the scorer adds about +0.007 over the NMS alone |
| E08c | Recall at matched precision | p8 >= 0.6 + NMS 8 | 0.820 | **0.798** | 0.8086 | | | 0.5825 | +0.014 recall at the published precision |
| E09 | NMS order by p4 (a second HGB, P(within 4 px)) | | 0.877 | 0.765 | 0.8171 | 0.645 | 0.562 | 0.6010 | keep the p4 order |
| E10 | NMS only when the tips are within T px; identity-gated NMS | T = 8/12/16; hard 8 / soft 10 | | | 0.806–0.809; 0.8176 | | | 0.593–0.595; 0.6017 | reject: duplicate pairs usually have tips far apart |
| E11 | **Learned pair classifier** (duplicate vs distinct neighbour; train1000 pairs with cross-fitted scores) | p8 >= 0.85, th 0.5 | 0.859 | 0.781 | 0.8184 | 0.629 | 0.572 | 0.5991 | keep: recall at the baseline level with +0.039 precision |
| E11b | | **p8 >= 0.9, th 0.4** | **0.875** | 0.769 | **0.8188** | 0.645 | 0.567 | **0.6033** | **best F1 at both tolerances** |
| E11c | | p8 >= 0.93, th 0.4 | 0.885 | 0.753 | 0.8134 | 0.659 | 0.560 | 0.6054 | best F1@4, but F1@8 drops |
| E12 | Larger seed pool (tip >= 0.02, NMS 2), scorers refitted | | 0.859 | 0.781 | 0.8182 | | | 0.5947 | reject: the weak seeds add nothing |
| E13 | Scorer without the field-map features (transfer test) | | | | | | | | AUC 0.851: reject |
| E14 | Tier 2: admit 0.7 <= p8 < 0.85 arms that are >= 20 px chamfer from every kept arm | 0.7/20; 0.5/12 | 0.849; 0.823 | 0.789; **0.806** | 0.8179; 0.8139 | | | 0.5957; 0.5875 | the recall-oriented operating point: F1@8 ties, F1@4 is worse |
| E15 | Context features (seed on another walk, overlap with longer walks) | v5 scorer + pair classifier | 0.865 | 0.777 | 0.8186 | | | 0.6017 | no gain: reject (AUC 0.8677 vs 0.8671) |

| E16 | Extra seeds from support-skeleton endpoints more than 8 px from any tip peak (569 val walkers) | scorers refitted on the union | 0.857 | 0.779 | 0.8163 | | | 0.5996 | reject: 61 missed GT arms become reachable, but they come with 249 FPs that p_invalid cannot separate |
| E17 | **BEST, real rollout** (`recall_decode.RecallDecoder()` defaults) | tip >= 0.05, NMS 4, no step-0 reject, p8 >= 0.90, dedup in p4 order, pair th 0.4 | **0.8751** | 0.7692 | **0.8188** | 0.6448 | 0.5668 | **0.6033** | identical to the replay. ΔF1 vs published: +0.0173 [+0.0113, +0.0234] at 8 px, +0.0180 [+0.0130, +0.0223] at 4 px (paired bootstrap over 180 val groups) |
| E17b | Same + hard step-0 gate p_invalid >= 0.9 | | 0.874 | 0.769 | 0.8185 | | | 0.6029 | saves only 3% of walker-steps: not worth it |
| E18 | **CHEAP variant, real rollout**: published seeds (tip >= 0.2) + step-0 gate p_invalid >= 0.8, scorers refitted for this pool (`clf_g08*`, `pairclf_g08`) | p8 >= 0.85, pair th 0.4 | 0.8601 | 0.7750 | 0.8154 | 0.6322 | 0.5697 | 0.5993 | recommended if the GPU budget matters |
| E18b | Cheap, replay | p8 >= 0.9 | 0.871 | 0.763 | 0.8137 | | | 0.6041 | |
| E19 | Recall-preserving point (replay) | v1, p8 >= 0.85, pair th 0.6 | 0.857 | **0.783** | 0.8183 | | | 0.5985 | same recall as published, +0.037 precision |

## Cost (val, batch 16, shared RTX GPU and a loaded CPU, so wall times are noisy)

- **CPU post-processing** (features, two scorers, dedup, pair NMS) for BEST: 12.9–14.2 ms/crop, against 10.5 ms/crop for the published host post on the same walkers (base peaks, smoothing, dedup). That is **+2.2 to +3.7 ms/crop** (`timing.py`, `timing.log`). Two pieces were needed to get there:
  - `fastgb.py`, a vectorised numpy predictor for the HGB models. Its output equals sklearn's to 1e-15. sklearn's own predict cost 3–800 ms per call under thread contention.
  - `fastres.py` (vectorised 2-px resampling) and `arm_features_fast`, which samples every channel once per crop.
- **GPU rollout** for BEST: +29% walker-steps and +7% recurrent iterations vs published (`work.py`). The low seeds (0.05–0.2) and the no-longer-rejected seeds walk on. Measured total decode was +13 to +23 ms/crop over four interleaved reps (`gputime*.log`), against a published total of about 46–65 ms/crop.
- **CHEAP**: +6% walker-steps, the same iterations, CPU post +~1 ms. Measured total **+2 to +5 ms/crop** (`final_cheap.log`).

## How to apply

```python
import sys; sys.path.insert(0, "$CAMPAIGN/ours_hc/lenses/recall")
import recall_decode as rd, hc
tracer, params = hc.load_tracer("cuda")            # published tracer and params, unchanged
dec = rd.RecallDecoder()                            # BEST (E17)
# CHEAP (E18):
# dec = rd.RecallDecoder(clf8=rd.HERE/"clf_g08.pkl", clf4=rd.HERE/"clf_g08_4px.pkl", pair=rd.HERE/"pairclf_g08.pkl",
#                        tau=0.85, pair_th=0.4, tip_thr=0.2, hard_reject=0.8)
arms = dec.decode(cache, tracer, params)            # {uid: [arm dicts with polyline base->tip, p8, p4, ...]}
```

It replaces the published decoder's seed gates and its tracer-internal dedup with a learned scorer and a learned pair-NMS. It is not a plain tracer-parameter override. The rollout is an instrumented copy of `trace_arms_noodle_batch` (`sup.trace_superset`) that also records the per-step state probabilities; the walker dynamics are the published ones. Fitted files: `clf_v1.pkl` (`fit_eval.py`), `clf_v1_4px.pkl` (`fit4.py`) and `pairclf_v1.pkl` (`pairs.py`), all fitted on train1000 candidates (`build_ds.py`) only. tau and the pair threshold were chosen on val.

## What I learned

1. **The published gates are not the problem by themselves.** With the published walks, 385 of the 1,038 misses already have a correct walk. Moving any single gate (tip threshold, invalid threshold, NMS, lost threshold, support gating) trades P against R almost one for one, and F1 stays at 0.79–0.804. The step-0 p_invalid is a weak separator on its own (AUC 0.82).
2. **A learned arm scorer over the whole walk separates better** (AUC 0.867). Its inputs are the state probabilities along the walk, stop reason, length, and support, centreline, progress, base and identity drift along the path. At the published precision it gives +0.014 recall (E08c). Train1000 is optimistic: Hydra has seen those crops, and 92% of train candidates are correct vs 72% on val. So the threshold has to be set on val and sits high (0.85–0.9).
3. **Duplicates and packed neighbours are the same geometric problem.** 146 GT arm pairs in val are within 8 px chamfer of each other (bases about 3 px apart, tips 15–30 px apart in packed StarSeg animals). A plain chamfer NMS removes 1.5 points of recall with them. A small learned duplicate-vs-neighbour classifier recovers most of that (R 0.769 → 0.781 at tau 0.85).
4. **The arms that remain missed are mostly not recoverable by decoding.**
   - 610 of about 1,050 have no walk within 8 px from any seed, at any threshold.
   - Of these, 337 are short arms (median 67 px) where Hydra has no tip response (tip heat about 0.02) and almost no support at the GT tip. This is the "short arms near the disc" weakness. It is a Hydra-field limit, and neither lower thresholds nor support-skeleton endpoint seeds fix it (E12, E16).
   - The rest are near misses at 8–12 px whose tips are about 21 px off: wrong-path walks, not truncations.
   - Lost stops never matter.
5. **The FPs that remain** (615 at tau 0.85): 279 near misses (8–12 px), 278 far, 58 duplicates. The near misses double-count as both FP and FN, so fixing walk geometry (the base/geometry lenses) would raise both P and R.
6. **Final trade-off.** BEST raises precision (+0.055) and gives up recall (−0.015) for +0.017 F1 at both tolerances. The recall-preserving point (E19) keeps R at 0.783 with P 0.857 and F1@8 0.818. Against YOLO26s-pose on val (0.799 / 0.596), BEST is ahead by +0.020 at 8 px and +0.007 at 4 px. CHEAP is ahead by +0.016 and +0.003. The 4-px margin is small: the 4-px gap is mostly localisation (base offset, flatness), which this lens does not address.
