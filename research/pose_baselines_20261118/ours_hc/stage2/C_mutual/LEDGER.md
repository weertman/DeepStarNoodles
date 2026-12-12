# C_mutual ledger: mutually aware walkers (stage 2, GPU1)

Reference (stage 1 chain, published tracer, `eval_tracer.py`): val F1@8 **0.8203** (P 0.8762 R 0.7711), F1@4 **0.6091**.
Plain decode 0.8015 / 0.5853. Short refreshed fine-tune floor (SETUP.md): chain about -0.003 @8.
All val numbers below come from `C_mutual/eval_mutual.py` (a copy of `stage2/eval_tracer.py` with the two-pass
mutual decode), which refits every learned part of the chain on train1000 for each tracer. Select only on val;
train only on train. No test file was opened.

## Design (round 1)

- **Model** (`mutual.py`): the first dense-stem conv gets a parallel 1-channel conv (`dense_stem.0.mask_conv`, 5x5,
  stride 2, zero-initialised) on a mask patch sampled exactly like the dense patch (33x33 at the walker). With zero
  weights the model equals the published tracer (checked: `sanity_published_pass2_norefit` reproduces 0.8203 / 0.6091
  bit for bit).
- **Mask semantics**: union of a ~5-px band along the arms that OTHER walkers own.
  - Training (`train_mutual.py`, copy of the stage-2 trainer): walker i sees all GT arms of the crop except its own
    matched arm (a false seed sees every GT arm); each other arm dropped per crop with p 0.25; the whole mask is
    empty with p 0.15 (pass-1 behaviour).
  - Inference (`eval_mutual.py`): pass 1 = WIDE trace with an empty mask + the stage-1 selection (stage-1 rescore and
    pair-NMS pickles, thr 0.65 / dup 0.4); pass 2 = PLAIN and WIDE retraces of every seed, where walker i sees the
    pass-1 selected arms whose seed is > 8 px from its own seed. The chain (rescore, NMS, EndFix) is then refitted
    on the pass-2 train1000 candidates and applied to the pass-2 val candidates.
- **Fine-tune**: `ft_mutual.sh` = the stage-2 single-study refreshed recipe (refresh_study g0031, lr 3e-5 constant,
  rollout 0.3 from the start, batch 1, AMP, unchanged loss), plus a separate LR multiplier on the mask conv.

## Failure analysis of the stage-1 chain on val (`analysis/fail*.py`, run `published_refit`)

- 4,801 GT arms, 1,099 FN at 8 px, 523 FP.
- **Touching arms** (distal 70% of the arm within 6 px of another GT arm): 1,062 GT arms (22%). Their recall is
  0.598, against 0.82 for free arms. They account for 427 of the 1,099 FN.
- FN by what the walker seeded at that tip (within 10 px) did:
  | | free | touching |
  |---|---|---|
  | no walker at the tip (tip map) | 373 | 166 |
  | a walker within 8 px exists (selection lost it) | 123 | 125 |
  | every tip walker crossed onto another arm (hop) | 63 | 86 |
  | best walker 8-16 px (near miss) | 105 | 48 |
  The 149 hops are the direct target of mutual awareness; near misses on touching arms are a secondary one.
- FP: 162 duplicates of an already matched arm, 46 merged (more than 20% of the arm on each of two GT arms), 198 near
  misses (<= 16 px), 42 far from every annotation.
- Of the touching FN with a good candidate in the pool, 78 were kept but lost in the one-to-one matching to a
  neighbouring arm (the candidate lies between two touching arms).

## Experiments

| id | hypothesis | change | train cost | val chain F1@8 | F1@4 | plain F1@8 / F1@4 | decision |
|---|---|---|---|---|---|---|---|
| sanity | zero-init model == published | published tracer converted, two-pass decode, --no-refit | 0 | 0.8203 | 0.6091 | 0.8015 / 0.5853 | exact reproduction |
| sanity_keepsel | same, with --keep-selected | published converted | 0 | 0.8202 | 0.6094 | 0.8015 / 0.5853 | code check (order-only change) |
| m1_nop2 | fine-tune drift alone | m1 = 2,000 updates, mask drop 0.25, empty 0.15, mask-conv LR x10, rollout 0.3; decoded single-pass (empty masks) | 2,000 upd, 54 min (GPU shared by 4-6 jobs, 0.62 upd/s) | 0.8175 | 0.6050 | 0.8011 / 0.5896 | the usual -0.003 fine-tune floor |
| m1_p2 | masks from the pass-1 selection fix hops | m1, two-pass decode, radius 8 | same | 0.8160 | 0.6026 | 0.7999 / 0.5885 | reject: -0.0015 / -0.0024 vs m1_nop2 |
| m1_keepsel | do not retrace selected walkers | m1, two-pass, selected pass-1 arms kept, others retraced | same | 0.8161 | 0.6034 | 0.7999 / 0.5885 | reject |
| m1_oracle | DIAGNOSTIC upper bound: perfect masks | m1, masks = GT arms whose tip is > 8 px from the seed (val and train1000) | same | 0.8125 | 0.6052 | 0.7962 / 0.5900 | even GT masks lose recall (R8 0.755 vs 0.769) |
| m2_oracle | stronger mask use | m2 = rollout 0.5, mask-conv LR x30; oracle masks | 2,000 upd, 60 min | 0.8086 | 0.6053 | 0.7903 / 0.5828 | worse at 8 px; P8 0.882 R8 0.747 |

### What the masks did (analysis/hopfix.py, lost.py, fail.py)

- Hops (149 FN where every tip walker ended nearer another GT arm; published chain). Same-seed walker's cost to its
  own arm after the change: m1_nop2 (no mask, noise) 7 fixed / 7 closer / 9 worse; m1 + GT masks 18 / 17 / 16;
  m2 + GT masks 21 / 26 / 14. So the mask steers a little, and more with stronger mask training, but most hops
  are unchanged. The plots (`analysis/hops_published.png`) show why: most "hops" are walkers running down the
  middle of two nearly parallel touching arms in blurred, upsampled crops, not clean jumps onto a neighbour.
- The recall loss with GT masks is not geometry: of the 124 arms m1_nop2 matched and m1_oracle lost, 100 still
  have a same-seed walker within 8 px. They lose in selection. The matched walker's seed lies 8.8 px (median) and
  up to 29 px (90th pct) from the GT tip, so with an 8-px exclusion radius many walkers see their own arm in
  the mask; training never shows that (own arm never masked; seeds within 20 px of a GT tip are not trained as
  false), and the walker's state confidences change, which moves the refitted rescorer.
- Duplicates do fall with masks (FP dup 165 -> 133 with GT masks), but the learned pair NMS already removes most.
| m2_nop2 | fine-tune drift of m2 | m2 weights, single pass, empty masks | (m2) | 0.8150 | 0.5990 | 0.8033 / 0.5835 | rollout 0.5 costs more than the published 0.3 (-0.005 / -0.010 vs published) |
| **m2_p2_r20** | own-arm exclusion radius 20 px (= training's ambiguous-seed radius) removes the side effect | m2, two-pass, pass-1 = m2 with empty masks, radius 20 | (m2) | **0.8196** | 0.6000 | 0.8041 / 0.5863 | mask effect vs m2_nop2: **+0.0046 [+0.0010, +0.0085] @8**, +0.0010 [-0.0046, +0.0059] @4. Net vs published: -0.0007 [-0.0062, +0.0041] @8, -0.0092 [-0.0162, -0.0032] @4 (the fine-tune drift) |

- m2_p2_r20 mutual metrics (fail.py) vs published chain: duplicates FP 152 (162), merged FP 38 (46), recall on
  touching arms 644/1062 = 0.606 (0.598), hops fixed 15 / closer 15 / worse 18 (hopfix.py).
- Conclusion so far: with a 20-px exclusion radius the mask does help at 8 px on the same weights, but every full
  fine-tune drifts below the published tracer, worst at 4 px. Next: freeze the published weights and train only
  the mask conv (`--train-only-mask`), so pass 1 is exactly the published tracer and pass 2 can only add the mask
  effect.
| m2_union_pub1 | keep every stage-1 candidate, add pass-2 retraces of non-selected seeds that moved > 3 px | pass 1 = published tracer, pass 2 = m2, radius 8 (should have been 20) | (m2) | 0.8188 | 0.6071 | 0.8015 / 0.5853 | reject (-0.0015 / -0.0020 vs published) |
| m3_nop2 | repulsion loss, drift | m3 = m2 + repel loss 1.0 (-log(1-0.9 mask) at the predicted step where the teacher target is mask-free); single pass | 2,000 upd, 57 min | 0.8172 | 0.6005 | 0.8024 / 0.5831 | drift as m1/m2 |
| m3_p2_r20 | repulsion makes walkers avoid other arms | m3, two-pass, radius 20 | (m3) | 0.8177 | 0.6012 | 0.8037 / 0.5851 | reject: mask effect +0.0005 / +0.0007 only; hops fixed 15, closer 16, worse 24 |
| m4_p2_r20 | clean mask effect: published weights frozen, only the mask conv learns (pass 1 == published exactly) | m4 = `--train-only-mask`, mask-conv LR 9e-4, rollout 0.5 (exposure only); two-pass radius 20 | 2,000 upd, 52 min | 0.8172 | 0.6058 | 0.7998 / 0.5879 | reject: vs published -0.0031 [-0.0073, +0.0008] @8, -0.0033 [-0.0087, +0.0010] @4; hops fixed 13 / worse 13; merged FP 49 (46), dup FP 164 (162), touching recall 629 (635) |
| m4_p2_r14 | radius 14 | m4, radius 14 | (m4) | 0.8159 | 0.6047 | 0.7975 / 0.5858 | reject (radius 20 > 14 > 8) |
| m2_union_pub1_r20 | candidate pool = stage-1 candidates + moved m2 retraces | pass 1 published, pass 2 m2, radius 20, union | (m2) | 0.8203 | 0.6070 | 0.8015 / 0.5853 | = stage 1 at 8 px, -0.002 at 4 px: no gain |
| m4_union_r20 | same with the frozen mask-only model | pass 1 = pass 2 base = published, m4 mask, radius 20, union | (m4) | 0.8190 | 0.6089 | 0.8015 / 0.5853 | = stage 1 within noise: no gain |

## Round 1 verdict (2026-11-20, 17:47-20:50 PST)

No configuration beats stage 1 (0.8203 / 0.6091). Best mutual results: m2_union_pub1_r20 0.8203 / 0.6070,
m4_union_r20 0.8190 / 0.6089, m2_p2_r20 0.8196 / 0.6000.

Why the direction does not pay here:
1. The cleanest test (m4: published weights frozen, only the zero-initialised mask conv trained, so the comparison is
   with the published tracer itself) gives -0.003 at both tolerances.
2. Even perfect masks (GT arms, `--oracle`) do not fix the target errors. With m2, 21 of the 149 hop FNs are fixed
   and 26 move closer, against 7 and 7 from fine-tune noise alone. Recall falls (R8 0.747) because walkers whose
   seed sits 8-29 px from their GT tip see their own arm in the mask; at a 20-px radius that side effect goes, but
   the gain goes with it.
3. The 149 "hops" are mostly walkers running down the middle of two nearly parallel touching arms in blurred,
   upsampled crops (`analysis/hops_published.png`), not clean jumps onto a neighbour, so knowing where the
   neighbour lies does not settle the geometry. The largest FN class, no tip walker at all (539 of 1,099), is
   out of reach of any tracer input.
4. Duplicates, the other thing masks remove, are already handled by the learned pair NMS (dup FP 162 -> 133 at
   best, offset by lost recall).
5. Every full fine-tune drifts below the published tracer (-0.003 to -0.005 @8, up to -0.010 @4 with rollout 0.5),
   which a mask gain of at most +0.005 @8 (m2, same weights) does not clear.
Status: blocked. Further mutual variants (a lockstep priority mask, masks from model rollouts) would face the
same ceiling, because even GT masks do not help.

## Files

`mutual.py` (model conversion, rasterisation, checkpoint I/O), `mutual_trace.py` (generated copy of the batch tracer
with per-walker masks and seed_xy), `train_mutual.py` (stage-2 trainer copy with teacher masks, `--mask-*`,
`--repel-weight`, `--train-only-mask`), `ft_mutual.sh`, `eval_mutual.py` (`--no-pass2`, `--radius`, `--oracle`,
`--keep-selected`, `--union`, `--pass1`), `run_evals.sh`, `analysis/` (fail.py, fail2.py, fail3.py, fail4.py,
lost.py, hopfix.py, viz_hops.py, hops_published.png). Checkpoints: `runs/m{1,2,3,4}*/last.pt`. Results:
`results.jsonl` (killed evals not included). Nothing in CORE/, SCRIPTS/ or the stage-2 shared files was edited.
No jobs left running.
