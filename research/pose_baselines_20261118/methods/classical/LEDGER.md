# classical — ledger

Classical pipeline, no neural networks, local CPU only (taskset -c 0-15, OMP 16 or 16 single-thread processes).
Code: `code/` (source of truth). Venv: `venv/` (numpy 2.5.5, scipy 1.18.1, scikit-image 0.26.0,
scikit-learn 1.9.1, opencv-python-headless 5.1.0.95). Models and prob caches: `runs/<exp>/` (local, small).
Official scoring: `harness/score.py` needs torch through the core_snapshot import; system python3 has no torch,
so `code/record.py` runs it with `$HOME/miniforge3/envs/pytorch-cu124/bin/python` and
`CUDA_VISIBLE_DEVICES=""` (CPU only). `code/scoring.py` is a torch-free copy of the matching rule used for fast
tuning; it reproduced the official numbers exactly on c01.

## Pipeline

1. `features.py`: per-pixel filter bank (ilastik style): per-image normalised Lab, Gaussian smoothings, gradient
   magnitude, Hessian eigenvalues + LoG at 10 scales (sigma 1-24), ridge-orientation-vs-radial alignment, radial
   distance from the crop centre (78 features).
2. `train_pixel.py`: HistGradientBoosting pixel classifier, 3 classes: arm centre tube (<= 2 px from an `arms_raw`
   polyline), disc (convex hull of arm bases), background. Pixels inside `ignore` polygons are not used
   (training only). Sampled pixels per crop: 500 tube, 200 disc, 500 near-arm background, 500 random background.
3. Auto-context (stage 2): a second HGB on the same filter bank plus 27 features computed from the stage-1
   probability maps (smoothed maps at 6 scales, Hessian of the tube map, coordinates relative to the estimated
   disc centre, ridge-vs-radial alignment). Stage 2 is trained on crops disjoint from stage 1.
4. Inference: classify every 2nd pixel (stride 2) and upsample the maps bilinearly (4x faster, no loss seen).
5. Decomposition (two variants, chosen on val):
   - `decompose.py` (skel): threshold tube map, union disc, fill holes, keep components near the disc,
     skeletonize, remove the disc, skeleton graph, multi-source Dijkstra from disc-contact pixels, one path per
     leaf, spur pruning by private-branch length, near-duplicate removal, per-arm mean-probability filter.
   - `track.py` (track): disc from the disc map; angular profile of the tube map in a ring outside the disc
     boundary; one seed per angular peak; greedy ridge following outward (turn limit, perpendicular snapping to the
     ridge, gap tolerance, stop at low probability / occupied pixels / disc / self-loop); filters on length and mean
     probability.

## Experiments (val, official scorer)

| exp | what | P | R | F1 | gF1 |
|---|---|---|---|---|---|
| px01 | smoke test: 300 crops, 42 feats; 20 val crops only, not scored | | | | |
| c01_px01skel | px02 maps (1500 crops, 42 feats, tube r3 + 10 px ignore band) + skel, t_tube 0.4 | 0.278 | 0.279 | 0.279 | 0.284 |
| c02_px03skel | px03 maps (78 feats, tube r2, no ignore band) + skel (t_tube 0.5, t_disc 0.3) | 0.326 | 0.297 | 0.311 | 0.308 |
| c03_px03track | px03 maps + track | 0.352 | 0.256 | 0.296 | 0.295 |
| c04_px04skel | px04 auto-context stage 2 (stage 1 = px03) + skel | 0.351 | 0.354 | 0.352 | 0.324 |
| c05_px04track | px04 + track | 0.413 | 0.319 | 0.360 | 0.350 |

| c06_px04track_tuned | px04 + tracker tuned (step 5, mean-prob filter 0.65, min len 40) | 0.629 | 0.304 | 0.410 | 0.360 |
| c07_px06track | px05 -> px06 auto-context (2031 + 2031 disjoint crops) + tuned tracker | 0.636 | 0.310 | 0.417 | 0.365 |
| c09_px06clfvar | px06 + tracker with 5 length variants per seed + trace HGB picks best variant (thr 0.3) | 0.636 | 0.329 | 0.433 | 0.371 |
| c08_px06clf | px06 + permissive tracker + trace HGB filter (thr 0.25) | 0.654 | 0.320 | 0.430 | 0.371 |
| c10_px06union2 | px06; candidates = tracker variants + skeleton paths (t 0.4, 0.5); trace HGB + overlap NMS | 0.643 | 0.375 | 0.474 | 0.408 |
| c11_px06union4 | as c10, skeleton paths at t 0.3-0.6 | 0.630 | 0.383 | 0.476 | 0.413 |
| c12_px06union_x | as c11 + 5 ridge-contrast/shape trace features | 0.645 | 0.386 | 0.483 | 0.415 |
| c13_px07track | stage-3 auto-context maps (px07) + tuned tracker | 0.620 | 0.342 | 0.441 | 0.388 |
| c14_px07union_x | px07 maps + union candidates + trace classifier h (trained on px06 train maps) | 0.630 | 0.404 | 0.493 | 0.434 |
| **c15_px07union_i** | px07 maps + union candidates + trace classifier i (trained on px07 maps of 1100 set-B train crops), thr 0.3, NMS 0.3 / 3 px | 0.649 | 0.402 | **0.496** | **0.429** |
| c16_px07union_j | as c15 + second tracker pass (step 3, blur 2.5) in the pool, thr 0.35 | 0.684 | 0.391 | 0.497 | 0.425 |
| c17_px08track | stage-4 maps (px08) + tuned tracker | 0.602 | 0.339 | 0.433 | 0.379 |
| c18_px08union_i | px08 maps + c15 decoder (trace classifier from px07 maps) | 0.636 | 0.399 | 0.490 | 0.428 |

Best = c15 (best.json). c16 is +0.0008 F1 but -0.004 group-macro F1 and slower (extra tracker pass); the
difference is noise, so the simpler c15 is kept. NMS grid on c15 (frac 0.2-0.45, radius 2-5 px) was flat
(0.492-0.499); not recorded separately.
c15 by arm count: 3-7 arms 0.379, 8-12 0.470, 13+ 0.584 (ours: 0.692 / 0.762 / 0.908).

End-to-end check through `harness/run_predictor.py` (predictor.py + `final_candidate/c15.json`, device cpu,
16 threads) on the first 48 val crops: F1 0.4234 vs 0.4223 from the float16 cached maps (46/48 identical arm
counts). Speed about 0.5 crops/s on 16 CPU threads (3 classifier passes per crop dominate).

Not kept (tuning only, local copy of the scorer, not in results.jsonl): post-hoc NMS of independent traces
(0.38), trace classifier with more capacity (1500 iters, 63 leaves: 0.464, overfits the optimistic train maps),
less capacity (150 iters, 15 leaves: 0.475), chamfer regression instead of classification (0.470).

Trace classifier training data: stage-2/3 maps on train crops (the pixel classifiers saw these crops, so the
maps are somewhat optimistic; val is never used for training). Labels: candidate within 8 px Chamfer of any
annotated arm.

Findings (round 1):
- The skeleton route was unstable: a too-small disc mask left a hole in the arm mask and the skeleton ran around
  the disc as a ring; filling holes fixed most of it.
- Oracle check (GT-rasterised maps, every 4th val crop): skel decomposition F1 0.912, track 0.855. The
  decomposition is not the bottleneck; the probability maps are.
- Auto-context gave the largest single gain (+0.05 F1).
- Tracker tuning on px04: per-arm mean-probability filter (t_mean 0.65) + min length 40 + step 5 -> F1 0.410.
  Post-hoc NMS of independent traces was worse than greedy occupancy (0.38 vs 0.41).
- Skeleton with the same filters on px04: best 0.386 (t_tube 0.4, t_mean 0.6, spur 12).
- Stage 3 auto-context (px07) added +0.024 F1 on the tracker and +0.01 on the union pipeline.
- Candidate pool recall (any candidate within 8 px of a GT arm) is about 0.61 on val; the selected set reaches
  0.40 recall. The remaining loss is in selection (trace classifier + NMS) and in the pool itself.
- Weakest strata: side/edge-on views (arm_pit, sleepy_stars) and 3-7 arm crops.

## Stage 4 (collected in round 1)

`code/run_s4.sh` trained px08 (stage 4, set-B crops, px07 context; 01:18-01:46). Val:
c17_px08track F1 0.433 (c13 on px07: 0.441); c18_px08union_i F1 0.490 with the px07 trace classifier
(c15: 0.496). Auto-context saturates at stage 3, so the px08 train-map cache was stopped and deleted.
Nothing is running.

## Round 2 (2026-11-18 01:49-04:35, local CPU, <= 16 threads)

Failure analysis of c15 on val (`code/analyze.py`): of 2872 missed arms, 1840 had no candidate within 8 px
(pool recall 0.617), 700 had one that scored below threshold, 332 lost to an overlapping wrong candidate. Of the
pool misses, 1389 were near misses (8-16 px; both ends off by ~25 px). Train-map optimism: c15 decoded on its own
train maps scores 0.634 vs 0.496 on val. Disc centre (mean of annotated arm bases, agrees with the landmarks within
5 px) is >30 px off in 25% of val crops (12% on train); an oracle disc location gives +0.033 F1.

| exp | what | P | R | F1 | gF1 |
|---|---|---|---|---|---|
| (local) ctx_px07 | trace-level auto-context (2nd trace HGB on relational features: competing candidates' scores, overlap, angular gaps, length vs confident arms; 5-fold OOF stage-1 scores) on px07 | 0.663 | 0.401 | 0.500 | 0.428 |
| c19_px11union_ho | stack retrained with 700 set-A crops held out of every stage (px09 A\H -> px10 B -> px11 A\H); trace classifier on unbiased held-out maps | 0.654 | 0.399 | 0.496 | 0.413 |
| (local) | same maps, old biased classifier i: 0.491; trace auto-context on held-out data: 0.490-0.493 | | | | |
| (local) disc_loc | learned disc-centre ranking (candidate peaks + tube-coverage-on-circles features, HGB): no better than the heuristic (28% vs 25% >30 px off); dropped | | | | |
| (stage-1 A/B) | tuned tracker on stage-1 maps: px09 baseline 0.339; px12 +24 texture/colour-context feats (structure tensor, local std, colour distance from the crop-centre colour) 0.369; px16 +12 colour-likeness ridge feats 0.372; px17 2x samples + 127 leaves 0.367; px18 tube radius 3 0.363 | | | | |
| c20_px15union_ho | extra-feature stack px12 -> px14 -> px15 (A\H, B, A\H) + trace classifier on px15 held-out maps; thr 0.35 | 0.686 | 0.410 | 0.513 | 0.428 |
| c21_px15union_ho2 | as c20, trace classifier on held-out maps of both stacks (px15 + px11, 1400 crop-maps) | 0.703 | 0.411 | 0.518 | 0.433 |
| (local) trim | trimmed variants of every candidate (base -0/8/16 px x tip 100/85/70%): pool recall 0.593 -> 0.656 but F1 0.484 (selection fails); dropped | | | | |
| (local) ens | average of px15 and px11 maps: 0.508; dropped | | | | |
| **c22_px15union_geo** | as c21 + geodesic minimal-path candidates (skimage MCP, cost 1/(0.02+p_tube), disc centre -> every distinct candidate tip); classifier retrained; thr 0.3 | 0.663 | 0.446 | **0.534** | **0.458** |
| (local) geo2/geo3/geo4 | + second cost power 2.5: 0.534; + skeleton-endpoint tips (t 0.25): 0.534; + t_seed 0.3 and skel_t 0.2-0.7: 0.532. Pool expansions saturate | | | | |
| (local) px21 | full-data stack (no hold-out, extra 2 feats; px19 A -> px20 B -> px21 A): tracker 0.461 (px15 0.457), with the c22 decoder 0.528 (classifier trained on other maps); not kept | | | | |
| (local) NMS / classifier capacity | NMS frac 0.2-0.4 x radius 2-5 x thr 0.3-0.4: 0.507-0.521; trace HGB leaves 15/31/63: flat | | | | |

Best = c22 (best.json, final_candidate/c22.json). c22 by arm count: 3-7 0.410, 8-12 0.498, 13+ 0.636.
End-to-end through `harness/run_predictor.py` (classical venv python, 12 threads) on the first 48 val crops:
F1 0.4589 vs 0.4583 from cached maps; 0.42 crops/s. Inputs in `runs/e2e/` (images symlink + val48.jsonl).

Findings (round 2):
- Pixel features were the biggest lever again: +24 texture/colour-context features gave +0.03 tracker F1 at stage 1
  and +0.017 F1 on the full pipeline (c19 -> c20). More samples, more leaves, wider tube labels did nothing.
- Geodesic minimal paths add a different kind of candidate (centred, gap-tolerant): pool recall +0.05, F1 +0.015.
- Selection-side changes (unbiased trace-classifier data, trace-level auto-context, NMS, capacity) are each <= 0.005.
- Holding out 700 crops costs about 0.01 tracker F1 at the map level, but makes the trace-classifier data unbiased;
  a full-data stack decoded with the held-out-trained classifier was not better.
- Code added: `analyze.py` (failure categories), `trace_ctx.py` (candidate dumps, `fit1` trace classifier,
  trace-level auto-context), `disc_loc.py` (dropped), features `--extra 1/2`, `--skip` hold-out in train_pixel,
  `geo`/`geo_tips_t`/`trim` options in trace_clf.candidates. Scripts: run_r2.sh, run_fe*.sh, run_r2x.sh, run_r2full.sh.
- Deleted superseded caches (px01-px05 val maps, px06 train maps, trim dumps, px17/px18 maps). Nothing is running.

## Round 3 (2026-11-18 04:24-07:5x, local CPU, <= 16 threads)

Failure analysis of c22 on val (all numbers local scorer, identical to the official one):
- Missed GT arms: 2143 tp; 1120 pool near-miss (best candidate 8-16 px), 359 pool far (>16 px), 777 good candidate
  scored < thr, 324 good candidate suppressed by NMS. Pool recall 0.69 (3-7 arms 0.63, 13+ 0.74), selected 0.45.
- 710 of the 1089 FPs are near misses (8-16 px from a GT arm). 94% of those run laterally offset or zigzag between
  touching arms (only ~20% of their points within 4 px of the arm); they are not length errors. Close-ups: blobby
  tube maps where arms touch (side views, dense small stars), paths between two arms or crossing from one to the next.
- Disc centre error > 30 px in 25% of crops; pool recall there 0.34 vs 0.85 for crops with < 15 px error.
  Oracle disc (GT arm-base centroid, restrict mode) with the c22 decoder: 0.573 (+0.04), replace mode 0.563.
- 104 crops (22%) have crop F1 < 0.2 and hold 1046 GT arms (46 tp): side views, very blurry dense stars, two stars.

| exp | what | P | R | F1 | gF1 |
|---|---|---|---|---|---|
| (local) consensus | + 12 trace features: number of candidates per generator within 4/8/12 px Chamfer, nearest-neighbour Chamfer | 0.667 | 0.440 | 0.530 | 0.455 |
| (local) t_disc | disc threshold 0.35 / 0.65 in the decoder (c22 classifier) | | | 0.520 / 0.528 | |
| (local) medoid | replace each selected arm by the score-weighted medoid of its pool neighbourhood (12 settings) | | | 0.506-0.529 | |
| (local) label tol | trace-classifier label <= 6 / 7 / 10 px, or graded weights | | | 0.532 / 0.533 / 0.530 / 0.532 | |
| (local) vote | Hough voting of ridge directions for the disc centre (alone: median error 32-44 px; x disc map: 24.7% vs 27.2% > 30 px); not used | | | | |
| (local) multidisc | decode under up to 4 disc hypotheses (disc components, disc-map peaks, crop centre), pick by summed classifier margin | | | 0.5344 (best bonus) | |
| (local) | oracle choice among those hypotheses only 0.547: the right centre is rarely among them | | | | |
| (local) snake | skimage active_contour refinement of selected arms (6 settings) | | | 0.29-0.48 | |
| (local) xprof | + 21 cross-section profile features (tube map and image L at lateral offsets -10..10 px, argmax offset stats) | 0.624 | 0.465 | 0.533 | 0.468 |
| (local) NMS base | NMS overlap ignoring points within rd+5/15/30 px of the centre (36 settings) | | | <= 0.5351 | |
| (local) 3 H sets | trace classifier on px15 + px11 + px22 held-out maps | | | 0.534 | |
| (local) ridge geo | extra geodesic family on a ridge-centred cost (tube x Hessian ridge strength): 0.529; replacing the plain geodesics: 0.522 | | | | |
| (stage-1 A/B) px23 | px12 + 9 Gabor energy features (3 wavelengths x 6 orientations, max/mean/radial alignment): tracker 0.367 vs px12 0.369 (gF1 +0.015); not carried on | | | | |
| c23_px22union_geo | stage 3 retrained with 6 geometric auto-context features (connectivity to the disc by grey-scale reconstruction, geodesic cost from the disc centre, radius/rd, angular arm-root profile); tracker 0.454 vs 0.457; classifier on px22 + px15 held-out maps | 0.658 | 0.441 | 0.528 | 0.455 |
| (local) ens | average of px15 and px22 maps, c22 decoder | | | 0.530 | |
| **c24_px24gmean** | px24 = stage-3 sibling HGB regressor of the distance to the nearest centreline (clip 12 px, R2 0.75); arm-centre map sqrt(p_tube x (1 - d/12)); classifier on px24-combined + px11 held-out maps; thr 0.3 | 0.678 | 0.447 | **0.539** | **0.470** |
| c25_px25gmean | as c24 with the regressor clipped at 6 px (px25, R2 0.60) | 0.679 | 0.438 | 0.533 | 0.457 |
| c26_px26gmean | as c24 with the regressor clipped at 20 px (px26, R2 0.83) | 0.654 | 0.446 | 0.530 | 0.452 |
| (local) c24 variants | regression map alone (1 - d/12): 0.534; product: 0.443 (c22 classifier); gmean with 1 H set 0.531, 3 H sets 0.532-0.533, 5x bagged 0.537 (thr 0.35); + 10 distance-map trace features 0.535-0.537 | | | | |

dmax 6 / 12 / 20 give 0.533 / 0.539 / 0.530: no trend, so the c24 gain is most likely noise around ~0.534.
Best = c24 (best.json, final_candidate/c24.json); +0.0055 F1 and +0.012 group-macro F1 over c22, which is at the
edge of trace-classifier noise (the same maps with other training sets or bagging give 0.531-0.537). c24 by arm count:
3-7 0.414, 8-12 0.508, 13+ 0.639. End-to-end through `harness/run_predictor.py` (classical venv, 12 threads, first
48 val crops): F1 0.4786 vs 0.4766 from the cached maps (45/48 identical arm counts); 0.40 crops/s. The predictor
now takes `dist_model`, `dmax`, `comb` and runs the regressor on the same feature stack (one extra HGB pass).

Findings (round 3):
- Selection is saturated: every selection-side change this round (consensus, cross-section, distance features,
  label tolerance, bagging, NMS variants, medoid, multi-hypothesis discs) landed within 0.530-0.537. The classifier
  cannot tell a 7 px candidate from a 9 px one, and most near misses run between touching arms.
- Map-side changes are also flat now: geometric context (px22), Gabor texture (px23) and map ensembles do not help.
  The distance regressor helps a little (c24) because its map dips between touching arms.
- The remaining errors are structural: touching/overlapping arms merge into blobs in the tube map, and the disc is
  misplaced in a quarter of the crops (oracle +0.04), mostly side views and very blurry dense stars.
- Code added: `vote.py`, `multidisc.py` + `eval_multi.py`, `consensus.py`, `medoid.py`, `refine.py` + `eval_refine.py`,
  `xprof.py`, `bag.py`, `dfeat.py`, `comb.py`, `cache_dist.py`, `oracle_disc.py` (diagnostic, uses val GT),
  `features.geo_context` / `gabor_features` (extra 3), `train_pixel --geo/--target dist/--dmax`, `trace_clf` geo_ridge
  options; scripts run_r3geo.sh, run_fe4.sh, run_r3dump.sh, run_r3dist.sh, run_r3dist6.sh.

Nothing is running after round 3. Dead-end caches deleted (ridge-geo/consensus/xprof/dist-feature dumps, px22
held-out maps, px23 val maps, px25/px26 held-out maps).

## Round 4 (2026-11-18 07:14-08:19 first attempt, which ended without notes; retried 13:06-15:15; local CPU, <= 16 threads)

The orchestrator calls this round 2 (retry); the ledger numbering continues at 4.

| exp | what | P | R | F1 | gF1 |
|---|---|---|---|---|---|
| (local) px27 cdist | stage-3 sibling HGB regressor of the distance to the disc centre (R2 0.985); Hough voting of the centre from it (circle/arc/ray, direct term): centre error > 30 px in 24.7-26.8% of val crops vs 27.2% for the heuristic; dropped | | | | |
| (local) px28 maps | px28 = stage-3 sibling regressor of an instance-separation score (1 - d1/12)+ x (d2 - d1)/(d2 + d1 + 1) (d1/d2 = distance to the nearest / second-nearest annotated centreline; + 300 gap samples per crop between touching arms), R2 0.53. Arm-centre maps: gsep sqrt(p s) 0.539, g24s 0.5435, gm_sep0.5 0.534 | | | | |
| c27_px28g3 | arm-centre map g3 = cbrt(p_tube x (1 - d/12) x s); classifier on px28-g3 + px11 held-out dumps; thr 0.35 | 0.709 | 0.442 | 0.544 | 0.468 |
| **c28_px28g3m24** | as c27, candidate pool = union of candidates on g3 and on the c24 gmean map (features on g3); thr 0.3 | 0.657 | 0.470 | **0.548** | **0.483** |
| (local) g3m3 | + third map (px15 tube) in the pool | | | 0.5455-0.5473 | |
| (local) postproc | smoothing (1-2 px), base extension (4-8 px), tip trim (97%) of the selected arms | | | 0.546-0.548 | |
| (local) set B | + c28 maps on 700 set-B train crops (seen by stage 2 only) as extra trace-classifier data | | | 0.548 | 0.483 |
| c29_px28g3m24_bag5 | c28 with a 5x bagged trace classifier, thr 0.35 | 0.699 | 0.453 | 0.550 | 0.473 |

Failure look (c28, viz in scratch): wide fluffy arms in clear top views still produce traces that run along an arm edge
or between two arms (Chamfer 12-27 px) next to correct ones; blurry low-contrast areas give wiggly geodesic paths.
More trace-classifier data (set B) and a bigger pool (3 maps) do nothing: selection is not data-limited.

Stage 4 (`run_r4s4.sh`): px29 = filter bank + context_features of the stage-3 g3 map + 16 `sibling_context` features
(raw/blurred px15 tube, px24 1 - d/12, px28 separation, Hessian of the separation map), trained on 1000 set-B crops
(seen by stage 2 only) in one feature pass with three targets (`train_pixel --target multi`: classes, centreline
distance, separation; 145 features). Predictor: `stage1_cfg` in the model args points at `runs/px29/stage3_cfg.json`.

| exp | what | P | R | F1 | gF1 |
|---|---|---|---|---|---|
| (local) | px29 maps with the c28 trace classifier (trained on stage-3 maps), thr 0.25 | 0.663 | 0.464 | 0.546 | 0.464 |
| (local) | classifier on px29 + px11 held-out dumps, thr 0.3/0.35 | | | 0.548 | 0.469 |
| c30_px29s4 | classifier on px29 + px28 held-out dumps, thr 0.3 | 0.669 | 0.472 | 0.553 | 0.474 |
| **c31_px29s4_bag5** | c30 with a 5x bagged trace classifier, thr 0.3 | 0.678 | 0.474 | **0.558** | 0.478 |

c31 by arm count: 3-7 0.457, 8-12 0.529, 13+ 0.645 (c28: 0.451 / 0.513 / 0.639). Best F1 = c31 (best.json,
`final_candidate/c31.json`); group-macro F1 is lower than c28 (0.478 vs 0.483), and each step this round
(c28 +0.009 over c24, stage 4 +0.005, bagging +0.005) is at the size of the trace-classifier noise; the sum,
+0.019 F1 over c24, is not.

Predictor: `workers` option (a fork pool of single-thread Predictors, `pworker.py`) maps the images of a batch over
16 processes; output identical to the sequential predictor on the 48-crop subset (and the sequential run matched
the cached-map pipeline exactly: F1 0.4987, 48/48 arm counts). Speed: sequential 0.25 crops/s, 16 workers
batch 16: 0.57 crops/s (48 crops, pool start included).
c31_e2e: `harness/run_predictor.py` with `final_candidate/c31.json` (16 workers, batch 16) on all 478 val crops
reproduces c31 exactly (F1 0.5578, same arms); 748.7 s, 0.64 crops/s on 16 cores.

| exp | what | F1 | gF1 |
|---|---|---|---|
| (local) bag10 | c31 with 10 bagged models instead of 5 | 0.556 | 0.477 |
| (local) 3 sets | bag5 on px29 + px28 + px11 held-out dumps | 0.554 | 0.476 |
| (local) mix pool | pool on px29 g3 + px29 gmean + px28 g3 (stage-3 and stage-4 maps), bag5 | 0.552 | 0.479 |

Findings (round 4):
- The instance-separation regressor (px28) is the only new map that helped (+0.005 alone, +0.009 with the two-map
  pool). Stage 4 with the sibling maps as context added about +0.005, bagging another +0.003-0.005 (noise level).
- Disc-centre regression (px27) does not localise the disc better than the disc-map heuristic.
- Pool and selection are saturated: a third map, mixed-stage pools, extra set-B training crops, 10 vs 5 bagged
  models, smoothing / base extension / tip trimming all land within 0.546-0.556.
- Code added: `dump2preds.py` (official preds from a dump + classifier[s]), `cache_multi.py` (one-pass multi-map
  cache), `pworker.py` + `workers` option in `predictor.py`, `sibling_context` (features.py), `train_pixel
  --target multi --stage1-cfg`, `trace_ctx --probs2` with several maps, picklable `bag.Bag`; scripts run_r4sep.sh,
  run_r4g3.sh, run_r4multi.sh, run_r4setB.sh, run_r4s4.sh. Dead-end caches deleted.
- (Collected in round 5 as c32.) RUNNING at the end of round 4 (started 15:12, local nohup/setsid, taskset 0-15, no tmux on this machine):
  `code/run_r4s4b.sh` -> px30 = stage 4 as px29 but on all 2031 set-B crops, then val/held-out caches, dumps and a
  bag5 trace classifier (log `runs/r4_s4b.log`, expected to finish about 16:50). Next round: read the bag thresholds
  in the log; if better than c31 (0.5578), write preds with `dump2preds.py ctx/val_px30g3m24.pkl
  px30/trace_clf_g3m24_34bag5.pkl THR out.json` and record it with `record.py`.


## Round 5 (2026-11-18 15:12-18:4x; orchestrator round 3; local CPU, <= 16 threads)

| exp | what | P | R | F1 | gF1 |
|---|---|---|---|---|---|
| c32_px30s4all_bag5 | stage 4 as c31 but on all 2031 set-B crops (px30, 4.05 M samples; collected from round 4's run_r4s4b.sh); bag5 on px30 + px28 held-out dumps; thr 0.3 | 0.667 | 0.475 | 0.555 | 0.481 |
| (local) oracle K | c31 scores, keep the top K after NMS with K = the GT arm count (val oracle, diagnostic only), score floor 0.05/0.1/0.15/0.2 | | | 0.534 / 0.539 / 0.545 / 0.553 | |
| c33_px31polar_bag5 | c31 stage 4 (same 1000 set-B crops) + 6 `polar_context` features of the stage-3 g3 map around the decoder disc centre (radial smoothing 6/12 px, angular 2nd derivative at 1.5/4 deg, angular non-max ratio, radial running minimum); bag5 on px31 + px28 held-out dumps; thr 0.35 | 0.690 | 0.452 | 0.546 | 0.460 |
| c34_xens_px29px30 | candidate-level ensemble: c31 pool (px29 maps, c31 bag) + c32 pool (px30 maps, c32 bag), greedy NMS over the union (overlap 0.2, r 3), thr 0.3; best of a 16-point NMS/thr grid (0.554-0.561) | 0.676 | 0.480 | **0.561** | 0.487 |
| c35_c31_nms02 | c31 with NMS overlap 0.2 (config change only) | 0.701 | 0.466 | 0.560 | 0.480 |
| (local) 3-way union | c34 + the c29 stage-3 pool (px28 maps, c29 bag), NMS 0.3 | 0.649 | 0.484 | 0.554 | 0.491 (0.496 at thr 0.3) |

- c32: twice the stage-4 training data does not help (0.555 vs 0.558; thr 0.25-0.4 0.548-0.555). Regressor fit R2
  on the training sample fell (dist 0.71 -> 0.69, sep 0.53 -> 0.50), i.e. less overfitting, but the maps are no better.
- Oracle arm count: even knowing how many arms each crop has, taking the top-K candidates is no better than the
  fixed threshold (0.553 vs 0.558). A count prior / per-crop adaptive threshold cannot help; the ranking itself is
  the limit (wrong candidates outscore right ones inside a crop).
- c33: polar-frame features (built for touching arms: radial smoothing keeps angular resolution, angular 2nd
  derivative dips between neighbouring arms) made val worse by 0.012 (0.546; c31 bag on px31 maps 0.543), although
  the pixel-level training fit was the same (acc 0.7999 vs 0.7993, R2 0.711/0.529 vs 0.710/0.526). Dropped; the
  `--polar` option stays in train_pixel/predictor (default off). Arms curve too much for a straight-ray frame, and
  the frame depends on the disc centre, which is wrong in a quarter of the crops.
- c34: the union of two stage-4 pipelines (1000 vs 2031 training crops) is +0.0016 F1 / +0.007 gF1 over c31 at the
  same NMS (c35), i.e. noise, for 2x inference; not adopted, and not wired into predictor.py.
- best.json stays c31 (verified end to end). c34 has the highest recorded val F1 (0.5614) but is not a predictor
  configuration; c35 (0.5598) is a config-only change within noise of c31.
- Failure look at c31 (val, per family F1: starseg 0.561, starseg_lab 0.540, arm_pit 0.564, sleepy_stars 0.583):
  low-recall crops are blurry side/edge-on views where arms are inferred from shape, and dense colour top views
  where touching arms merge.

- Code added: `features.polar_context` + `--polar` (train_pixel, predictor), `xens.py` (candidate-level ensemble of
  val dumps, each scored by its own classifier), `run_r5polar.sh`; `run_r5chain.sh` is broken (its pgrep matched the
  launching shell) and was not used. px31 map caches deleted; px30 caches kept for a possible ensemble.
- RUNNING at the end of round 5 (started 18:10, local setsid, taskset 0-15): `code/run_r5iters.sh` -> px32 = c31's
  stage 4 (same 1000 set-B crops) with `--iters 1000` for the regressors (log `runs/r5_iters.log`, expected about
  19:30). Next round: read the bag5 lines in the log; if better than c31 (0.5578), write preds with
  `dump2preds.py ctx/val_px32g3m24.pkl px32/trace_clf_g3m24_34bag5.pkl THR out.json` and record with `record.py`.

## Next ideas (after round 5)

- The method is flat at 0.555-0.561 F1 for two rounds of map-side work (c28-c35); ours is 0.801. Larger stage-4 data,
  polar features, arm-count priors and pipeline unions all failed to move it beyond noise.
- Running (px32): the stage-4 distance/separation regressors hit the 400-iteration cap in px29/px30 (cls stops at
  ~100); 1000 iterations might sharpen the separation map (R2 0.50-0.53). Collect it first.
- Otherwise freeze c31: config + models in best.json, predictor verified on all val crops, then the harness `--bench`.

## Next ideas (after round 4)

- The method is at about 0.55 F1 (ours 0.801); round 4 gained +0.019 over round 3, mostly from the separation map.
  Remaining structural errors are unchanged (touching/wide arms, misplaced disc in ~25% of crops).
- If another round is spent: stage 4 on all 2031 set-B crops (1000 used now), and a separation target at a second
  scale (dmax 6 / 20). Otherwise freeze c31 (config + models listed in best.json; predictor already verified end to
  end on all val crops) and run the harness `--bench` timing.

## Next ideas (after round 3)

- The pipeline is close to flat (~0.534 +- 0.005). The two structural gaps are (1) touching arms merging in the
  tube map and (2) a misplaced disc in a quarter of crops (oracle +0.04). Ideas that address them directly:
  an instance-separating pixel target (e.g. "between two arms" boundary class from pairs of annotated arms closer
  than ~12 px), and disc localisation from a dedicated disc-centre regressor (distance to the arm-base centroid).
- Classifier noise is +-0.005: freeze with a 5x bagged trace classifier if the next round changes nothing else.
- Round 4 should mostly confirm the frozen candidate (full run_predictor pass on all val crops, timing).

## Next ideas (after round 2)

- Stage-1 extra=2 features through the held-out stack (px16 was +0.0025 F1 / +0.012 gF1 at stage 1).
- Disc localisation remains a +0.03 oracle gap; try a two-pass decoder (re-estimate the centre from the selected
  arms' bases / the geodesic distance map, then re-decode) or Hough voting along tube-ridge orientations.
- Geodesic candidates from several start points (disc boundary points, not only the centre) and with ridge-centred
  cost (Hessian ridge of p_tube), and length variants of geodesic paths only.
- Cross-fitted (2-fold) stages so every stage and the trace classifier use all train crops without bias.

## Older ideas (round 1)

- Cross-fitted maps for the trace-classifier training set (the current train maps are optimistic because one
  pixel stage saw those crops); more train crops for the trace classifier.
- Better seeds: about 20% of GT arms had no candidate near their base; try seeds from skeleton endpoints and
  from the angular profile at two radii.
- Pixel-classifier labels: an extra "arm flesh" class from a width estimate (distance to the nearest
  low-probability pixel), or regression of the distance to the centreline.
- Disk use: runs/ holds about 5 GB of float16 probability caches; delete the px02-px05 caches when no longer needed.


## Round 6 (2026-11-18 18:11-; orchestrator round 4; local CPU, <= 16 threads)

px32 (round 5's `run_r5iters.sh`, stage 4 with 1000-iteration regressors) had only just started (18:10); stopped at
18:20 before its fit finished to free the cores for experiments with a clearer hypothesis (px30 had already shown that
a better-fitted stage 4 does not give better maps). Not collected; nothing of it is used.

Loss decomposition of c31 on val (`diag6.py`, val GT, analysis only): 4801 GT arms, pool recall 0.730, recall 0.474.
By decoder-centre error (distance to the GT arm-base centroid):

| centre error | crops | GT arms | pool recall | recall | precision |
|---|---|---|---|---|---|
| < 15 px | 256 | 2613 | 0.892 | 0.635 | 0.792 |
| 15-30 px | 105 | 1031 | 0.761 | 0.445 | 0.639 |
| > 30 px | 117 | 1157 | 0.338 | 0.137 | 0.289 |

False positives (`fpcat`, scratch): in good-centre crops (436 FP) half are near misses (Chamfer 8-12 px) and 65% end
> 15 px from the nearest GT tip; in the other crops (647 FP) 93% start > 15 px from the GT base (wrong disc).
The > 30 px crops are side / fan views (arm bases on an arc at one edge of the disc) and wrong-star picks; the disc
map is biased there, not noisy (flip TTA and model averaging leave the error rate at 24-25%).

| exp | what | P | R | F1 | gF1 |
|---|---|---|---|---|---|
| (local) sel6 | NMS ordered by a regressed Chamfer distance (HGB on log chamfer, OOF on the held-out dumps) mixed with P(match): log p - lam * r, lam 0.5-4, or accept on the mixed score | | | 0.530-0.5585 | 0.42-0.483 |
| c36_px29_cropfeat_bag5 | + 16 crop-level disc-quality / layout features (disc max, mass, fragmentation, centre offset from disc and tube mass, angular asymmetry of the tube mass, ring coverage) | 0.676 | 0.472 | 0.556 | 0.478 |
| c37_ens2930maps_bag5 | map-level ensemble: mean of the px29 and px30 stage-4 maps, bag retrained on averaged held-out maps (c31 bag on them: 0.552-0.557) | 0.667 | 0.471 | 0.552 | 0.475 |
| (local) TTA v | flip TTA of the whole px29 map stack (plain + vertical flip, `predictor tta`/`flip`), c31 bag, thr/NMS grid | | | 0.545-0.556 | 0.452-0.480 |
| (local) tol 6 / 10 | trace labels at Chamfer <= 6 or <= 10 px instead of 8 (thresholds re-tuned) | | | 0.558 / 0.554 | 0.479 / 0.468 |

- Flip TTA: a flipped pass changes the maps a little (g3 corr 0.984, disc corr 0.873 on one crop) but averaging does
  not move the centre error (> 30 px in 24.3% vs 24.5%) or F1; the h-flip val cache was stopped unfinished. Code kept
  (`Predictor(tta=[...])`, `cache_multi --flip`), default off.

Tip / base maps (`run_r6tb.sh`): px33 = two stage-3 sibling regressors on the px15 feature stack (same 1331 crops and
px14 context as px28; `train_pixel --target tb --dmax 16`): tip / base proximity = cone 1 - d/16 around every annotated
arm's last / first point, + 300 extra samples inside each cone set per crop. Fit R2 tip 0.556, base 0.808 (13 min
train, 4 caches of 5-8 min, 16 cores). `tbfeat.py` adds 11 trace features: tip map at the end, base map at the start,
max tip response inside the trace (15-85%) and its position, max base response past 25% and its position, tip map 8-16
px beyond the end, base map 8-16 px before the start, raw end / start values, tip-peak count of the crop.

| exp | what | P | R | F1 | gF1 |
|---|---|---|---|---|---|
| **c38_px29_tipbase_bag5** | c31 maps and pool + the 11 tip/base trace features; bag5 on px29 + px28 held-out dumps; thr 0.35 | 0.692 | 0.474 | **0.5627** | 0.480 |

- Grid: thr 0.25 / 0.3 / 0.35 / 0.4 at NMS 0.3: 0.5576 / 0.5611 / 0.5627 / 0.5589 (c31: 0.553-0.558 over the same grid);
  NMS 0.2-0.25: 0.556-0.561. By arm count 3-7 0.458, 8-12 0.529, 13+ 0.657. +0.005 over c31 (edge of the bag noise,
  but the whole threshold curve moved up).
- Predictor: `stage1_extra.aux_models` (px33 regressors evaluated as extra siblings inside the stage-3 predictor; no
  extra feature pass) and `tb_feats` in the config; `final_candidate/c38.json`. `harness/run_predictor.py` on all 478
  val crops reproduces the cached-dump result exactly (F1 0.5627, arm counts equal in 478/478 crops); 1141.8 s =
  0.42 crops/s on 16 cores while the machine was loaded by other jobs (load average 28-50; c31 was 0.64 crops/s).
- best.json -> c38 (previous best c31 kept in its `previous_best`).

Disc-free candidates (`tbcand.py`, `trace_clf.add_tb_candidates`, `trace_ctx dump --tb`, config `tb_cands`): minimal
paths (cost 1/(0.05 + smoothed g3)) from every tip-map peak (>= 0.35, 9x9 NMS, <= 40) back to the nearest base-map peak,
one multi-source Dijkstra per crop, about 20 paths per crop. Pool recall on every 3rd val crop: < 15 px centre error
0.917 -> 0.929, 15-30 px 0.773 -> 0.814, > 30 px 0.353 -> 0.416.

| exp | what | P | R | F1 | gF1 |
|---|---|---|---|---|---|
| c39_px29_tipbase_cands_bag5 | c38 + the disc-free tip -> base paths in the pool (dumps re-made with `--tb ... --cfg '{"tb_cands": 1}'`), bag5 retrained; thr 0.3, NMS 0.25 | 0.663 | 0.487 | 0.5614 | **0.492** |

- c39: recall +0.013 and group-macro F1 +0.012 over c38 (the new paths help the misplaced-disc crops), but precision
  falls by the same amount and F1 does not rise (grid thr 0.25-0.4 x NMS 0.2-0.3: 0.554-0.5615). Not adopted for F1;
  the best gF1 recorded so far. Not run end to end, but the predictor supports it (`tb_cands` travels in the
  classifier's cfg, `runs/r6/trace_clf_tbc_bag5.pkl`).
- (local) mean of the c38 and c39 bags on the c39 pool: 0.5594-0.5626, gF1 0.476-0.494; no gain.
- Lesson: HistGradientBoosting with OMP_NUM_THREADS=16 on taskset 0-15 stalled for 40+ min (61 threads) while the
  machine ran at load average 50-58 from other jobs; the same bag with OMP_NUM_THREADS=8 took 5.5 min (`run_r6tbc.sh`).
- Round 6 summary: best F1 0.5578 (c31) -> 0.5627 (c38, verified end to end, best.json). Selection-side variants
  (Chamfer-regression ordering, crop-level features, label tolerance) and map averaging (flip TTA, px29 + px30
  ensemble) all stay at 0.552-0.558; only new pixel evidence (px33 tip / base maps) moved the curve.
- Code added: `diag6.py` (loss decomposition by centre error, val GT, analysis only), `sel6.py`, `cropfeat.py`,
  `evalclf.py`, `tta_avg.py`, `tbfeat.py`, `tbcand.py`; `train_pixel --target tb`; `Predictor(tta, flip, aux_models,
  stage1_extra)`, config `tb_feats`; `trace_clf.add_tb_candidates`, `union_clf_multi(tb_maps)`; `trace_ctx dump --tb`;
  `bag.py --tol`; `cache_multi --flip`; scripts run_r6tta.sh, run_r6ttaeval.sh, run_r6tb.sh, run_r6tbc.sh.
- Deleted dead-end caches: ensemble / TTA map caches and dumps, crop-feature dumps, runs/sel6. Kept: px33 caches,
  `ctx/*_tb.pkl` and `ctx/*_tbc.pkl` dumps, px30 caches.
- Nothing is running at the end of round 6.

## Next ideas (after round 6)

- The tip / base maps are the first new pixel evidence to help since px28. Extensions with a mechanism: (1) a stage-4
  version of px33 (tip/base regressors on the px29 feature stack, trained on the set-B crops) for sharper maps; (2) a
  base-map-weighted disc estimate (centre = base-peak centroid) for crops whose disc blob disagrees with the base peaks;
  (3) keep the tb candidates only when the crop's base peaks are far from the decoder disc (c39 gains recall in bad
  crops but loses precision in good ones).
- Otherwise freeze c38 (best.json; verified end to end) and run the harness `--bench` (keep OMP threads <= 8 if the
  machine is loaded).

## Round 7: freeze (c38)

- No experiment was running at the start (tmux is not installed locally; no setsid jobs left). Round 5's px32 was
  stopped in round 6 and never collected.
- `final/`: `predictor.py` (harness interface; subclasses a frozen copy of the inference code in `final/code/`),
  `config.json` (c38 settings, model paths relative to `final/weights/`), `weights/` (11 pickles + stage-3 link
  file, 33 MB), `requirements.txt` + `setup_env.sh` (uv, Python 3.12.3, the exact local venv pins), `README.md`.
  Path handling: `final/code/predictor.py::_res` maps the absolute development paths stored inside the pickles
  (`.../runs/<run>/<file>`) onto `final/weights/<run>/<file>`.
- `workers` / `threads` default to `auto` = min(16, CPU affinity, cgroup CPU quota): 16 locally under taskset 0-15,
  7 on pose-c (container quota 7.65 CPUs).
- Bug found by the harness benchmark on the pod: the worker pool was forked lazily at the first multi-image batch;
  the benchmark warms up at batch 1 in the main process first (OpenMP threads of the tree models), and the pool
  forked after that hung (libgomp after fork; children asleep on a futex, 1 s CPU in 36 min). Fix: the pool is
  forked at the end of `Predictor.__init__` (also applied to `code/predictor.py`). Outputs unchanged.
- Val check (`harness/run_predictor.py`, 478 crops, batch 16, local 16 cores): F1 0.5627, P 0.6922, R 0.4741,
  gF1 0.4801; polylines identical to `runs/r6/e2e_c38_val.json` in 478/478 crops, both before the pool fix
  (952 s = 0.50 crops/s) and after it (985.5 s = 0.49 crops/s; load average 20-28 from other jobs). Pod pose-c, 16 val crops: identical to local. Recorded as `c38_final`
  (results.jsonl; not a new experiment). best.json gains a `frozen` entry.
- Preliminary timing: pose-c (A40 in use by dlc / armseg at 100% GPU, 24-38 GB; our method uses only the CPU),
  `--bench --batch-sizes 1,8,32 --bench-crops 64` -> `final/prelim_timing.json`: batch 1 0.11 crops/s (latency
  p50 8.6 s, p90 10.2 s), batch 8 0.12, batch 32 0.14 crops/s, with 7 worker processes; pod load average 9-19 on a
  7.65-CPU quota during the run, so a lower bound. The first attempt hung at batch 8 (the fork bug above) and was
  killed after 52 min.
- Freeze done: c38 is the frozen classical baseline. Total: 39 scored configurations (results.jsonl, plus the
  c31_e2e and c38_final end-to-end re-runs), 0 GPU hours.

## Final readout (2026-11-19): single-pass variant and test predictions

- The frozen c38 has no TTA, no map ensemble and no multi-scale; its pixel stack is one cascade evaluated once per
  crop. The only ensemble is the 5x bagged trace classifier (mean of 5 HistGradientBoosting models with seeds
  100-104). Single-pass variant `final/config_single.json` = config.json with `trace_clf` set to bag member 0 alone
  (`final/weights/r6/trace_clf_tb_m0.pkl`, seed 100, extracted from the frozen bag, not retrained). Member 0 was
  fixed in advance (not picked as the best member). Everything else is unchanged.
- Threshold for the single model chosen on the cached val dump (`code/evalclf.py ../runs/ctx/val_px29g3m24_tb.pkl`):
  member 0 at NMS 0.3, thr 0.25 / 0.30 / 0.35 / 0.40 / 0.45: F1 0.5493 / 0.5528 / 0.5549 / 0.5531 / 0.5465
  (NMS 0.2 thr 0.35: 0.5550, kept 0.3 as frozen). Chosen thr 0.35, NMS 0.3 (the frozen values). For reference,
  members 1-4 alone at thr 0.35 / NMS 0.3: 0.5582, 0.5596, 0.5607, 0.5586; bag5 0.5627.
- Official val score of the single-pass predictor (`harness/run_predictor.py`, 478 crops, batch 16, taskset 24-39,
  837 s; `harness/score.py` with the pytorch-cu124 python on CPU): P 0.6791, R 0.4691, F1 0.5549, gF1 0.4749,
  by arm count 3-7 0.4431, 8-12 0.5238, 13+ 0.6496, median Chamfer 4.08 px; same as the cached-dump number.
  Files: `final/val_preds_single.json`, `final/val_metrics_single.json`; best config `final/val_preds.json`
  (= `final/verify/val_preds.json`, F1 0.5627).
- Test predictions (label-free `test_public/crops.jsonl`, 553 crops, not scored): `final/test_preds.json`
  (config.json, 970 s) and `final/test_preds_single.json` (config_single.json). Script `final/run_readout.sh`,
  log `final/readout.log`. config_single.json and the member-0 pickle copied to pose-c (md5 checked).

## Final readout, base version (2026-11-19)

- Rule for the paper: base performance only (one trained model, one pass, no ensembles/TTA/soups). The frozen c38
  bag5 is an ensemble; the member-0 single-pass variant above was fixed in advance, not selected.
- Selection: all 10 single trace classifiers (c38 bag `trace_clf_tb_bag5` m0-m4 on `ctx/val_px29g3m24_tb.pkl`, c39
  bag `trace_clf_tbc_bag5` m0-m4 on `ctx/val_px29g3m24_tbc.pkl`), each alone, thr 0.20-0.50 x NMS 0.2/0.25/0.3
  (`code/base_select.py`, `final/base_select/`). Best per member: c38 m0-m4 0.5560 / 0.5609 / 0.5596 / 0.5612 /
  0.5591; c39 m0-m4 0.5599 / 0.5570 / 0.5601 / 0.5622 / 0.5628. Chosen: c39 m4 (seed 104), thr 0.35, NMS 0.2.
- `final/config_base.json` + `final/weights_base/r6/trace_clf_tbc_m4.pkl` (copied to pose-c, md5 checked).
  Official val (harness, 478 crops, 869 s on cores 24-39): P 0.7015, R 0.4699, F1 0.5628, gF1 0.4882, 3-7 0.4585,
  8-12 0.5333, 13+ 0.6519, median Chamfer 4.07 px; equal to the cached-dump number. Test predictions without labels:
  `final/test_preds_base.json`.
