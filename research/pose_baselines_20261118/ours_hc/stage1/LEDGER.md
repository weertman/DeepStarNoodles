# Stage 1 integration ledger (2026-11-20, 13:20-14:10 PST)

Val (478 crops, 4,801 GT arms) only for selection. Every fitted model was fitted on train1000 by the lens that
built it; this stage refits nothing. No test file opened. Hydra and tracer weights, hc.py, the caches,
core_snapshot and MODELS are unchanged. Lens code was copied read-only into `s1dec/` (see REPORT.md).

References (val): published decode F1@8 0.8015 (P 0.820 R 0.784), F1@4 0.5853. YOLO26s-pose F1@8 0.7993
(P 0.855 R 0.751), F1@4 0.5964.

Method: one GPU trace per candidate pool (`dump.py`: stock tracer, param overrides, raw arm dicts pickled),
then every lens model scored once per candidate (`pre.py`: rescore arm score + pair-duplicate matrix, dedup
q + pair matrix, shape-filter probability, GT cost matrices), and selection rules replayed on CPU (`sel.py`).
Geometry steps (EndFix) re-run per selected set (`stageb.py`). `ev.py` is a vectorised copy of the paper's
matcher; it gives exactly hc.score's numbers (checked on the published dump, the final cache replay and the
end-to-end predictions).

Starting point: rescore and recall lenses are the same lever (learned arm scorer + learned pair NMS over a
wider seed pool) and reach the same point (0.8187/0.6047 and 0.8188/0.6033); dedup (0.8121/0.5987) and the
shape filter (0.8069/0.6022) are weaker versions of it. I took rescore as the base because it runs the
stock tracer (recall needs an instrumented rollout and +13-23 ms/crop GPU for its 0.05 seeds), then added
the other lenses one at a time.

## Steps

| # | idea | change | P@8 | R@8 | F1@8 | P@4 | R@4 | F1@4 | ms/crop | decision |
|---|---|---|---|---|---|---|---|---|---|---|
| S0 | published decode | dump `base` | 0.8200 | 0.7838 | 0.8015 | 0.5988 | 0.5724 | 0.5853 | - | reference (reproduced) |
| S1 | rescore lens | WIDE trace (suppress off, tip 0.1, invalid 1.01) + Rescorer thr 0.65 dup 0.4 | 0.8746 | 0.7696 | 0.8187 | 0.6459 | 0.5684 | 0.6047 | 2.3 CPU | base of the chain (reproduces the lens) |
| S2 | dedup lens pair model | replace / max / mean of rescore's pair matrix with dedup's (thr 0.6-0.7, dup 0.3-0.5) | 0.8782 | 0.7671 | 0.8189 | 0.6485 | 0.5665 | 0.6048 | - | reject: same as rescore's pair model (best 0.8190/0.6052 is rescore's own at dup 0.3) |
| S3 | score ensemble with dedup q | s = (1-w) s_res + w q_dd, w 0.15/0.3/0.5, thr 0.55-0.75 | 0.8749 | 0.7659 | 0.8167 | 0.6500 | 0.5690 | 0.6068 | - | reject: moves along the same P/R frontier (8 px down, 4 px up) |
| S4 | score ensemble with shape filter | s = (1-w) s_res + w p_shape, same grid | 0.8884 | 0.7546 | 0.8161 | 0.6621 | 0.5624 | 0.6082 | - | reject: same frontier |
| S5 | ensemble with recall lens scorer | recall p8/p4 on the same candidates (instrumented rollout, tip >= 0.1); linear (w 0.25/0.5) and rank averages, thr sweep | 0.8705 | 0.7742 | 0.8195 | 0.6410 | 0.5701 | 0.6035 | +GPU instrumentation | reject: same frontier (best sums 0.8167/0.6074, 0.8192/0.6042); the two scorers disagree on 6% of arms but averaging does not help |
| S6 | **+ EndFix (bases lens)** | learned end-point corrector after selection | 0.8762 | 0.7711 | **0.8203** | 0.6507 | 0.5726 | **0.6091** | +3.1 CPU | **keep**: +0.0016 @8, +0.0044 @4, +0.0095 @2 |
| S7 | + shape filter as a 2nd stage | shape-lens HGB on the selected set, drop lowest 2/4/6/8% (then EndFix) | 0.8843 | 0.7625 | 0.8189 | 0.6601 | 0.5693 | 0.6113 | +2.9 | reject: F1@8 drops (0.8189/0.8163/0.8140/0.8105) for +0.002-0.005 @4; same frontier |
| S8 | output smoothing window 1 | selection on published sw5 polylines, output sw1 polylines, + EndFix | 0.8755 | 0.7705 | 0.8196 | 0.6523 | 0.5740 | 0.6107 | ~0 | reject: F1@8 drops |
| S9 | output smoothing window 3 | as S8 with sw3 | 0.8760 | 0.7709 | 0.8201 | 0.6533 | 0.5749 | 0.6116 | ~0 | reject: F1@8 -0.0002 |
| S10 | smoothing window 3 throughout | tracer smooth_window=3, rescore on sw3 polylines, + EndFix (thr 0.65) | 0.8755 | 0.7721 | 0.8206 | 0.6514 | 0.5745 | 0.6105 | 0 | reject on parsimony: +0.0003/+0.0014 is far inside the bootstrap noise and adds a val choice (thr 0.6/0.7: 0.8188/0.6076, 0.8171/0.6117) |
| S11 | re-tune thr/dup with EndFix last | thr 0.6-0.7 x dup 0.3-0.5 (15 points) | 0.8752 | 0.7728 | 0.8208 | 0.6478 | 0.5720 | 0.6075 | - | keep lens defaults 0.65/0.4: the surface is flat (F1@8 0.816-0.821, F1@4 0.605-0.611); best F1@8 point 0.625/0.3 gives 0.8208/0.6075, best sum 0.65/0.3 gives 0.8205/0.6094 |
| S12 | diagnostic: constant lateral offset | signed GT-pred offset in the arm normal frame on 8-px matches | | | | | | | | no fix: mean -0.21 px, 46% positive, |offset| 2.38 px on val vs 1.37 px train1000; no curvature correlation on val (r -0.006) |
| S13 | diagnostic: per-family offsets | mean GT-pred (x,y) on matches | | | | | | | | starseg_lab val +0.54 px x for ours and +0.27 px for YOLO, ~0 on train1000: an annotation property of val; not fixable legitimately |
| E2E | **final predictor** | `predictor.py` + `config.json`, harness batch 8, images -> Hydra -> tracer -> chain | 0.8764 | 0.7707 | **0.8201** | 0.6497 | 0.5713 | **0.6080** | 4.7 post (GPU maps) | **final** (harness/score.py F1 0.8201; hc.score F1@4 0.6080). Batch 16: 0.8200/0.6078. The 0.001 gap to the cache replay at 4 px is Hydra numerical noise from images vs cache (a few arms) |

## Ablation (remove one component, val, cache replay; `abl.py`, `ablation_val.json`)

| chain | P@8 | R@8 | F1@8 | P@4 | R@4 | F1@4 | F1@2 |
|---|---|---|---|---|---|---|---|
| FULL: WIDE + rescore + pair NMS + EndFix | 0.8762 | 0.7711 | 0.8203 | 0.6507 | 0.5726 | 0.6091 | 0.2546 |
| - EndFix | 0.8746 | 0.7696 | 0.8187 | 0.6459 | 0.5684 | 0.6047 | 0.2451 |
| - WIDE seeds (published seed gates, suppress off) | 0.8816 | 0.7565 | 0.8143 | 0.6583 | 0.5649 | 0.6080 | 0.2567 |
| - WIDE seeds, thr re-tuned 0.6 | 0.8756 | 0.7623 | 0.8151 | 0.6519 | 0.5676 | 0.6068 | 0.2561 |
| - learned pair NMS (none) | 0.7286 | 0.7950 | 0.7604 | 0.5388 | 0.5880 | 0.5624 | 0.2337 |
| - learned pair NMS, replaced by dedup_simple rule | 0.8755 | 0.7675 | 0.8180 | 0.6515 | 0.5711 | 0.6087 | 0.2562 |
| - rescore (published decode + EndFix) | 0.8228 | 0.7865 | 0.8043 | 0.6041 | 0.5774 | 0.5904 | 0.2464 |
| swap rescore for dedup lens (default seeds + learned q + pair NMS) + EndFix | 0.8624 | 0.7705 | 0.8139 | 0.6388 | 0.5707 | 0.6029 | 0.2532 |
| published decode | 0.8200 | 0.7838 | 0.8015 | 0.5988 | 0.5724 | 0.5853 | 0.2364 |

## Cost (`timing.py`, `check_gather.py`, `timing_val.json`; loaded 64-core box, shared RTX GPU)

- GPU trace, WIDE vs published params, 3 interleaved reps: 68-71 vs 65-67 ms/crop (+2 to +5 ms; the extra
  walkers from tip 0.1 and the no-longer-rejected seeds; the tracer's own host dedup is skipped).
- Post chain, single thread: rescore 2.2-2.4 ms/crop + EndFix 3.1-3.2 ms/crop from CPU maps.
- From GPU maps (the predictor's case): first version copied the full (B,18,512,512) logits to the host for
  rescore features: 15-17 ms/crop. Replaced by one batched gather of exactly the pixels the features read
  (`s1dec/gather.py`) and one batched grid_sample per end for EndFix: 4.7-5.4 ms/crop, outputs identical to
  the lens reference code on all 478 val crops (`check_gather.py`). Removing a nested threadpool_limits
  (about 4 ms per call) saved another ~0.3 ms/crop.

## Files

`dump.py`, `run_dumps*.sh` (GPU traces), `pre.py` (all lens scores per candidate), `sel.py`, `stageb.py`,
`ev.py`, `lib.py`, `g1.py` (S2-S4), `g2.py` (S6-S7), `g3.py` + `rec_cands.py` (S5), `g4.py` (S8-S9), `g6.py`
(S11), `abl.py`, `boot.py`, `diag_lat.py`, `diag_fam.py`, `timing.py`, `check_gather.py`, `prof2.py`.
`results.jsonl` holds every scored configuration (2-8 px where computed). `g1.json`, `g3.json` hold the
selection grids. Final: `predictor.py`, `config.json`, `s1dec/`, `val_preds.json`, `val_metrics.json`,
`bootstrap_val.json`.
