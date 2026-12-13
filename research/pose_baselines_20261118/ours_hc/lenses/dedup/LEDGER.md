# Lens: dedup (duplicates and merged arms)

Started 2026-11-20 11:28 PST. Val only for selection; anything fitted is fitted on train1000.
Raw tracer output is dumped once with the built-in suppression OFF (`dump_raw.py`), then every post-hoc rule is
evaluated on CPU (`fasteval.py`: same greedy matcher as `hc.score`, reusing the per-arm x GT Chamfer matrix; verified
identical to `hc.score` on the baseline and on the no-suppression set).

Reference (val): base F1@8 0.8015 (P 0.820 R 0.784), F1@4 0.5853. YOLO26s-pose F1@8 0.799, F1@4 0.596.

## Diagnosis (E1-E4)

- E1 reproduce: built-in `_suppress_duplicates_and_fragments` re-applied post hoc to the unsuppressed dump gives exactly
  0.8015 / 0.5853 (4,589 arms). No suppression: 5,172 arms, F1@8 0.7635 (P 0.736 R 0.793), F1@4 0.5613.
- E2 labels of the 5,172 raw arms (scorer's 8 px matching): 3,807 TP, 572 DUP (unmatched but within 8 px of a GT),
  793 FP (no GT within 8 px). Built-in suppression drops 278 DUP, 120 FP, but also 185 TP (mostly swapped for the
  DUP partner; net recall loss 0.009) and KEEPS 294 DUP.
- E3 oracle ceilings: drop every DUP and nothing else: F1@8 0.8099, F1@4 0.5955 (ceiling for de-duplication alone at
  the scorer's own labels). Best keep-choice oracle (keep the arm nearest GT among chamfer<7 pairs): 0.8107 / 0.6031.
  So de-duplication alone can add ~+0.008 at 8 px and ~+0.01-0.018 at 4 px; it cannot by itself lift 4 px clearly
  above YOLO (0.596) unless the kept arm is also the better-placed one.
- E4 what the remaining 793 FPs are (val): 407 near misses (Chamfer 8-12 to a GT), 239 off any GT, 126 partly on a GT,
  12 merged (lie on two GT arms), 9 fragments/overshoots on one GT. Merged arms are rare in val (12/5,172).
- Why duplicates survive: duplicate pairs (DUP + the TP for the same GT) have Chamfer median 3.2 px (95% 8.7) but
  TIP DISTANCE median 17 px (5-95%: 8-40 px): they come from a second tip-heat peak along the same arm (or a
  neighbouring / unannotated tip) whose walker converges onto the arm; it is not two seeds on one tip. Their identity
  distance is 0.87 median, 95% 2.05, while real neighbouring arms (TP-TP pairs) have idd median 2.44, 5% 0.98:
  identity gating at 1.2 (built-in) lets ~25% of duplicates through, and the overlap gate 0.55 lets ~25% more through
  (shorter arm only partly on the longer). Real neighbouring arms: Chamfer 5% 4.5 px, median 15 px.
  In a duplicate pair, length picks the better (nearer-GT) arm only 62% of the time, tip score 66%.

## Experiments

| # | idea | change | P@8 | R@8 | F1@8 | P@4 | R@4 | F1@4 | ms/crop | decision |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | baseline | built-in suppression | 0.820 | 0.7838 | 0.8015 | 0.5988 | 0.5724 | 0.5853 | 2.3 (built-in, CPU) | reference |
| 1 | no suppression | suppress_duplicates=False | 0.736 | 0.793 | 0.7635 | 0.541 | 0.583 | 0.5613 | 0 | reject |
| 5 | Chamfer NMS c=5, default order | drop if Chamfer<5 | 0.8241 | 0.7815 | 0.8022 | 0.6027 | 0.5715 | 0.5867 | | |
| 6 | Chamfer NMS c=8 | drop if Chamfer<8 | 0.8483 | 0.769 | 0.8067 | 0.6206 | 0.5626 | 0.5902 | | |
| 7 | built-in OR Chamfer<8 | | 0.850 | 0.7686 | 0.8073 | 0.622 | 0.5624 | 0.5907 | | |
| 8 | built-in OR Chamfer<6 | | 0.8403 | 0.7748 | 0.8062 | 0.6149 | 0.567 | 0.5899 | | |
| 9 | overlap-only, no identity gate | ov_short>=0.4 | 0.8489 | 0.7686 | 0.8067 | 0.6227 | 0.5638 | 0.5918 | | identity gate hurts at every value (0.8 -> 0.79) |
| 10 | Chamfer<6 OR ov_short>=0.5, order tip score | | 0.8495 | 0.770 | 0.8078 | 0.6257 | 0.5672 | 0.5950 | | best simple rule so far |
| 11 | keep-order variants at c=5/7 | length / tip / base-to-centre / state conf / steps | | | 0.801-0.807 | | | 0.584-0.593 | | tip score best at 4 px; base-centre worst |
| 12 | merge dropped duplicate into kept arm | average overlapping part (w 0.5/0.3) and/or prepend the dropped arm's proximal piece (base) / distal piece (tip) | 0.850 | 0.7705 | 0.8083 | 0.6241 | 0.5657 | 0.5935 | ~1 | reject: duplicates are not independent samples; averaging/extension does not improve 4 px |
| 13a | tracer tip_seed_separation 8/12/16 (built-in supp.) | seed NMS | 0.820/0.824/0.835 | 0.783/0.779/0.763 | 0.8011/0.8004/0.7973 | | | 0.5849/0.5848/0.5821 | 0 | reject: real neighbouring tips are as close as duplicate seeds; recall loss. With the simple rule on top: 0.8074/0.8056/0.8000 |
| 13b | tracer tip_nms_radius 6/8 | | 0.824/0.829 | 0.781/0.774 | 0.8019/0.8005 | | | 0.5871/0.5860 | 0 | reject (with rule on top 0.8073/0.8043) |
| 13c | tracer identity_scale 0.35/0.5/0.7/0.85/2.0 | identity attention width | 0.777/0.783/0.800/0.810/0.852 | 0.799/0.804/0.796/0.789/0.745 | 0.788/0.7935/0.7977/0.7997/0.7949 | | | 0.567/0.571/0.578/0.582/0.586 | 0 | reject: < 1 finds more arms (no-supp. recall 0.818 at 0.5) but more FPs than dedup removes; with learned dedup 0.811/0.810/0.811 vs 0.812 at 1.0 |
| 14 | learned arm-quality order | logistic on 21 arm features (tracer scores + Hydra fields sampled along the trace), fitted train1000, TP vs not; val AUC 0.849 (GBM 0.851) | 0.8505 | 0.7715 | 0.8091 | 0.6257 | 0.5676 | 0.5952 | | small gain over tip-score order |
| 15 | learned pair duplicate classifier | logistic on 20 symmetric pair features, fitted train1000 (same-GT vs different-GT pairs); val AUC 0.905 (Chamfer alone 0.902); greedy by q, drop if p_dup>0.3 | 0.8531 | 0.7732 | 0.8112 | 0.6265 | 0.5678 | 0.5957 | | |
| **16** | **BEST: 15 + drop arms with q<0.2** | `dedup.dedup_arms` | **0.8606** | **0.7688** | **0.8121** | **0.6344** | **0.5668** | **0.5987** | **3.4 CPU (1 thread; 0.2 ms for the built-in it replaces)** | **adopt**; paired group bootstrap (180 groups, 2000 draws) vs base: +0.0106 [+0.0071, +0.0146] @8, +0.0134 [+0.0099, +0.0169] @4 |
| 17 | grid q_min 0-0.3 x p_dup 0.2-0.5 | | | | 0.8101-0.8121 | | | 0.5947-0.5996 | | flat; 0.2/0.3 kept (q 0.25-0.3 trade 0.0005 @8 for +0.0008 @4) |
| 18 | learned dedup on tracer variants | id 0.85/0.7/0.5, nms 6 | | | 0.8110/0.8099/0.8108/0.8118 | | | 0.5953/0.5926/0.5878/0.5982 | | reject; default tracer best |
| 19 | pairwise preference swap | logistic on arm-feature differences predicting which duplicate is nearer GT (train1000; val AUC 0.715), swap the kept arm if p>0.5-0.7 | 0.8601 | 0.7684 | 0.8117 | 0.6349 | 0.5672 | 0.5991 | | reject (noise) |
| 20 | merged arms: drop arms with a sharp turn (>60..110 deg over 12 px) | | 0.8605 | 0.7642 | 0.8095 | 0.6344 | 0.5634 | 0.5968 | | reject: 1% of TPs turn >95 deg (tip hooks); merged arms are only 12/5,172 in val |

Simple unfitted fallback (`dedup.dedup_simple`, exp 10): +0.0063 [+0.0026, +0.0101] @8, +0.0097 [+0.0060, +0.0132] @4.
Duplicates after each method (val, near-identical pairs with Chamfer < 8 px per 100 predictions): built-in 6.08,
simple 1.26, learned 0.79 (other methods in VERIFIED: 0.3-1.8). Remaining DUP-labelled arms: 153 -> 44 -> 37.

Train1000 (in-sample for the two logistic models; tracer overfit): built-in 0.9492/0.8957 -> learned 0.9577/0.9039.

## Merged arms (lens part 2)
12 of 5,172 raw val arms lie on two GT arms. All six inspected (figs/merged.png) are walkers seeded on a spurious tip
peak (end of a bend, or between two arms) that cross laterally onto the neighbouring arm and run to its base: they
are not one trace spanning two full arms. Splitting at sharp turns does not separate them from real arms (exp 20), and
the arm-quality filter (q<0.2) already removes most. Not worth a dedicated rule.

## What remains (outside this lens)
After de-duplication the FPs are dominated by near misses: 407 FPs with Chamfer 8-12 px to a GT; for 236 of them the
GT is unmatched (so a geometric fix converts FP+FN into a TP). Those near misses are shifted traces with both ends
off (median base error 15 px, tip error 13 px), not just short bases. 4 px F1 is limited by geometry (base offset),
not duplicates: even the de-dup oracle is 0.5955-0.603 at 4 px.

## Files
- `dedup.py` (apply), `dedup_models.json` (fitted coefficients, train1000), `apply_example.py` (end-to-end, verified
  on a fresh GPU trace: 0.8121 / 0.5987).
- `dump_raw.py`, `diag.py`, `pairs.py`, `armfeats.py`, `pairfeat2.py`, `fasteval.py`, `posthoc.py` (analysis);
  `sweep1-3.py`, `learn1-4.py`, `grid.py`, `turn.py`, `merge.py`, `eval_dump.py`, `bootstrap.py`, `timing.py`.
- `raw/` dumps (no test data), `figs/` (duplicate pairs, close real pairs, merged arms), `results.jsonl` (103 rows).

Train1000 (fit split; tracer and Hydra are overfit there: F1@8 0.949) shows the same ordering: built-in 0.9491/0.8957,
Chamfer<6 0.9545/0.8996, ov_short>=0.4 no-id 0.9556/0.9008.
