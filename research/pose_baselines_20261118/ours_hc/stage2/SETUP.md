# Stage 2 setup: evaluate and fine-tune models under the stage-1 decoding chain

Folder: `$CAMPAIGN/ours_hc/stage2` (below: `$S2`).
Python: `PY=$PY`. Every experiment is in `LEDGER.md` and
`results.jsonl`. Nothing in CORE/, SCRIPTS/ or the repo was edited. Code runs from `core_snapshot`; copied scripts
are in `scripts/`, copied stage-1 decode and fit code in `s1fit/` (originals in `s1fit/ref/`).

## 1. Evaluate a tracer (and optionally a Hydra): `eval_tracer.py`

```bash
cd $S2
CUDA_VISIBLE_DEVICES=1 taskset -c 36-47 $PY eval_tracer.py --tracer PATH/tracer.pt --name MYRUN \
    [--hydra PATH/hydra.pt] [--override '{"smooth_window": 3}'] [--wide-override '{}'] [--grid] [--no-refit]
```

What it does:
- (a) Hydra maps. With the published `hydra.pt` (the default) it reads `ours_hc/cache_val` and
  `cache_train1000`. Any other Hydra is cached once into `caches/<sha8>/{val,train1000}`; this takes about 85 s and
  28 GB. The Hydra checkpoint's stored config must carry the frozen train split hash (`cd8c6f9e…`); see pitfall 1.
- (b) Two traces of val and train1000. PLAIN uses the checkpoint's own params, with the invalid-seed threshold
  resolved to 0.6, plus `--override`. WIDE is PLAIN plus `suppress_duplicates=False, tip_threshold=0.1,
  invalid_seed_threshold=1.01`, plus `--wide-override`.
- (c) Refits on train1000, with the lens logic unchanged (`s1fit/fitting.py`):
  - two arm classifiers on the WIDE candidates (8-px and 4-px labels);
  - the pair-duplicate classifier;
  - the four EndFix regressors, on the 8-px matches of the PLAIN trace, using the reference basefix features.
  - `--no-refit` uses the stage-1 pickles instead.
- (d) Val: rescore, then pair NMS (thr 0.65, dup 0.4), then EndFix. It reports P/R/F1 at 2, 3, 4, 5, 6 and 8 px
  (paper matcher), the same without EndFix, and the PLAIN decode. `--grid` adds a thr 0.55-0.75 × dup 0.3-0.5
  surface (+52 s).
- (e) Writes these files to `runs/<name>/`:
  - `result.json`
  - `val_preds.json` (final polylines per uid)
  - `val_preds_plain.json`
  - `models.pkl`
  - `val_cands.pkl` (WIDE candidates with score, dup matrix and keep mask)

  It also appends a row to `results.jsonl` and prints one summary line.

Paired group bootstrap of two runs (180 split groups):
`$PY boot.py runs/A/val_preds.json runs/B/val_preds.json` prints the delta, the 95% CI and P(delta <= 0) at 4 and
8 px. Use `val_preds_plain.json` for the plain decode.

**Reproduction (published tracer + hydra.pt).** `runs/published_refit` gives chain P8 0.8762, R8 0.7711,
**F1@8 0.8203**; P4 0.6507, R4 0.5726, **F1@4 0.6091**; F1@2 0.2546, F1@3 0.4693, F1@5 0.6964, F1@6 0.7505.
Plain decode: 0.8015 / 0.5853. This is identical to the stage-1 cache replay, and all 7 refitted models give the same
predictions as `stage1/s1dec/*.pkl`. The end-to-end image predictor of stage 1 gave 0.8201 / 0.6080, a Hydra
numerical difference between images and cache.

**Timing** (A6000 GPU1, shared): 235 s wall without `--grid`, 290 s with it; 6.4 GB RAM.

| step | time |
|---|---|
| val, 2 traces + features | 61 s |
| train1000, 2 traces + features | 139 s |
| rescore fit | 3 s |
| EndFix fit | 20 s |
| apply | 1 s |

`--no-refit` takes 69 s. With a second job on the same GPU, expect 245-280 s.

## 2. Training data for tracer fine-tuning (all 4,062 train crops, published hydra.pt)

| path | content | size | built by (time) |
|---|---|---|---|
| `train_cache/` | FIXED frozen-output study: contract, indexes, `cache/train/*.npz` (4,062), `cache/validation/*.npz` (478), manifests. Format of `train_noodle_tracer.py` | 31 GB | `logs/run_train_cache.sh` (43:45, serial writer) |
| `refresh_study/` | one REFRESHED generation `cache/generations/g0031` (pixel-space flips, quarter turns, colour jitter, Hydra rerun; seed 20261011, cycle 31, so draws the published 30 cycles never used), active `cache/train_manifest.json` | 28 GB | `logs/run_refresh_gen.sh 31` (6:26 with `--cpu-workers 12`) |
| `val_fixed_template/` | fixed val cache (`cache_fixed_split`, hydra.pt, published normalization) that the trainers score after every epoch | 3.2 GB | smoke run; hard-linked into each refreshed run |
| `splits/` | `train_index.csv`, `validation_index.csv` copied from DATA/noodles_final_20261026/splits (**no test index**) | | |

Fixed cache command (as run):
```bash
DEEPSTARNOODLES_ROOT=$DSN_REPO CUDA_VISIBLE_DEVICES=1 taskset -c 36-47 \
$PY scripts/cache_frozen_outputs.py --stage all --cohort all --cache-splits train,validation \
  --split-dir $S2/splits --checkpoint $DSN_REPO/MODELS/hydra.pt \
  --output $S2/train_cache --device cuda:0 --batch-size 8 --num-workers 6
```
Normalization: `scripts/noodle_tracer_published_normalization.json` (a repo copy; its `frozen_checkpoint_sha256` is
hydra.pt's).

## 3. Fine-tune recipe

**Use refreshed generations (the published recipe).** The fixed cache degrades val; see pitfall 2.

Single study, N epochs × S updates, from MODELS/tracer.pt:
```bash
cd $S2
STUDY=$S2/refresh_study AUG=--no-augment CPUS=8-19 ./finetune.sh NAME 1 2000 [--seed 20261121 ...]
# expands to:
# taskset -c 8-19 $PY scripts/train_noodle_tracer.py --study-root $S2/refresh_study --validation-study-root $S2/train_cache \
#   --out-dir runs/NAME --device cuda:0 --seed 20261120 --init-checkpoint MODELS/tracer.pt \
#   --normalization-json scripts/noodle_tracer_published_normalization.json \
#   --epochs 1 --lr-decay-epochs 1 --steps-per-epoch 2000 --warmup-epochs 0 --lr 3e-5 --min-lr 3e-5 \
#   --rollout-probability 0.3 --rollout-from-start --batch-size 1 --num-workers 4 --context-mode single \
#   --hidden-size 128 --pretrained-rgb --freeze-rgb --no-augment --amp
#   (env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, DEEPSTARNOODLES_ROOT=..., CUDA_VISIBLE_DEVICES=1)
```
- The default `STUDY` is the fixed `train_cache`, with `--augment` (output flips, quarter turns and 0.02 logit noise).
- The loss and every other trainer default are unchanged; they equal the published `training_signature`.
- lr 3e-5 is the published run's final LR, and rollout 0.3 its final rollout share.
- Outputs: `runs/NAME/{last.pt,best.pt,metrics.csv,progress.json}`. `progress.json` now also records CUDA
  max-allocated and reserved memory.
- `last.pt` is overwritten every epoch. Run `./snapshot_epochs.sh NAME` alongside to keep `last_eN.pt`.

Multi-cycle published recipe (a fresh generation every cycle, prefetched while the previous cycle trains):
```bash
CPUS=36-47 ./finetune_refreshed.sh NAME CYCLES STEPS [AUG_SEED=20261120] ["extra trainer args"]
# -> runs/NAME/training/gNNNN/last.pt ; final in runs/NAME/final.json ; driver log runs/NAME/logs/driver.log
```
This runs the copied `train_noodle_tracer_refreshed.py` with `--checkpoint MODELS/hydra.pt`, the published
normalization, `--split-dir splits --cohort all --validation-cohort all --init-checkpoint MODELS/tracer.pt`,
`NOODLE_CACHE_CPU_WORKERS=12`, and `--trainer-args "--hidden-size 128 --lr 3e-5 --min-lr 3e-5 --warmup-epochs 0
--rollout-from-start"`. The fixed val cache is hard-linked from `val_fixed_template`. A smoke test (2 cycles × 30
updates) ran end to end. Each generation (~28 GB) is deleted after its cycle unless `--keep-generations` is set.

**Throughput and memory** (A6000, batch 1, AMP):

| condition | updates/s |
|---|---|
| alone (sharing the GPU with a ~17%-util lab job) | 1.77 (2,000 updates in 1,127 s) |
| while a refreshed generation runs | 1.3 |
| two trainers on one GPU | 1.1-1.2 each |

Fixed costs:
- In-trainer validation: ~4.4 min per epoch (teacher loss plus 478 single-crop free rollouts).
- Start-up: ~30 s.
- Generation: 6.5 min per cycle. It is prefetched, but it slows training while it runs.

Budget for one published-size cycle (4,000 updates): ~40 min of training, plus 4.4 min of validation, plus ~2 min
lost to the overlapping generation, so **~47 min per cycle**. Add ~4.5 min per `eval_tracer.py` run. A 2,000-update
single-study run took 29 min end to end.

Peak GPU memory is 9.3-11.2 GB allocated (= reserved) with `expandable_segments:True`, well under 20 GB. Without it,
reserved memory grew to 21.6 GB within 200 updates (pitfall 3).

**Short fine-tune check** (val, `eval_tracer.py`, paired bootstrap against the published run R1; details in
`LEDGER.md`):

| run | chain F1@8 | chain F1@4 | plain F1@8 | plain F1@4 |
|---|---|---|---|---|
| published (R1) | 0.8203 | 0.6091 | 0.8015 | 0.5853 |
| refreshed g0031, 2,000 upd, seed 20261120 | 0.8170 (-0.0033 [-0.0070, +0.0002]) | 0.6076 (-0.0015 [-0.0066, +0.0039]) | 0.8040 (+0.0025) | 0.5883 (+0.0030) |
| refreshed g0031, 2,000 upd, seed 20261121 | 0.8177 (-0.0026 [-0.0064, +0.0009]) | 0.6067 (-0.0024 [-0.0072, +0.0020]) | 0.8033 (+0.0019) | 0.5888 (+0.0035) |
| FIXED cache + output aug, 2,000 upd | 0.8136 (-0.0067 [-0.0108, -0.0031]) | 0.5996 (-0.0095 [-0.0164, -0.0032]) | 0.8023 | 0.5828 |
| FIXED cache + output aug, 4,000 upd | 0.8168 (-0.0035) | 0.5943 (-0.0148 [-0.0235, -0.0061]) | 0.7992 | 0.5680 |

**Verdict.** With the published (refreshed) recipe and the unchanged loss, a short fine-tune does not degrade val
beyond noise. The plain decode gains +0.002 to +0.0035, and the chain is within 0.0024 at 4 px. The chain shows a
small 8-px loss (-0.003) in both seeds, with each CI touching 0, and re-tuning thr/dup with `--grid` does not
recover it. That -0.003 is the floor a stage-2 tracer change must clear. The seed-to-seed spread of a
2,000-update fine-tune is ~0.001.

## Pitfalls

1. **Never use `MODELS/hydra/epoch_060.pt` or `endpoint_mse_best.pt`.**
   - epoch_060 was trained on an older July split (train 3999 / val 471, stored in its config), not the frozen
     split. With it, the published tracer scores an impossible val 0.862 / 0.709 (chain) and 0.854 / 0.693 (plain).
   - The repo's `generate_refreshed_tracer_cache.py`, and therefore the refreshed driver, *defaults* to it. The
     copies in `scripts/` now default to hydra.pt and the published normalization.
   - `eval_tracer.py` refuses any Hydra whose config lacks the frozen `train_index_sha256`.
     `--allow-foreign-hydra` exists for code tests only.
   - The leaky run is kept as `runs/INVALID_LEAKY_*`, with its caches deleted.
2. **The fixed cache degrades the tracer.** The train crops were Hydra's training images, so their maps are much
   cleaner than val's: 8-px match rate 95% vs 82%. Fine-tuning on them, even with output flips and noise, hurts
   val, worst at 4 px. Train on refreshed generations instead (`finetune_refreshed.sh`, or `STUDY=refresh_study
   AUG=--no-augment`). The fixed `train_cache` is still the right input for analyses and for new losses that need
   a stable cache.
3. **Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.** The launchers set it. Without it, the
   variable-length BPTT (up to 96 steps × all arms of a crop) fragments the allocator: 21.6 GB reserved for
   ~10 GB allocated.
4. **sklearn HistGB with many OpenMP threads on this loaded box is 50-100× slower** (304 s for the rescore fit).
   `s1fit` fits each model single-threaded in parallel processes (`joblib`): 3 s and 20 s. Predictions run
   single-threaded. Check `mpstat -P ALL` for busy cores before choosing `taskset`; cores 36-51 were sometimes
   fully loaded by other jobs.
5. **Exact reproduction depends on EndFix training features.** The vectorised GPU features (`endfix.features_batch`)
   differ from the reference `basefix.arm_features` by ~5e-5. That changed two EndFix regressors and moved the
   chain to 0.8205 / 0.6078. Training rows therefore use the reference features, and inference uses the stored GPU
   grid samples, as in stage 1. Treat ±0.001 (8 px) and ±0.0013 (4 px) as refit noise.
6. **No test data.**
   - `cache_frozen_outputs.py` defaults to `--cache-splits train,validation,test`, and its contract step reads
     `test_index.csv` and the test shapes.
   - The copy accepts a split dir without a test index, and `$S2/splits` has none. Always pass `--cache-splits
     train,validation`.
   - Never point any script at `DATA/.../splits` (which holds `test_index.csv`) or at `test_locked`.
7. **The stock rollout ramp gives epoch 1 zero rollouts**, whatever `--rollout-ramp-epochs` is set to. The copy
   adds `--rollout-from-start`; use it when warm-starting a finished tracer.
8. **Fresh augmentation draws need a new seed or cycle.** A refreshed draw is a function of (seed, cycle, row), so
   seed 20261011 with cycles 1-30 reproduces the published run's exact draws. The launcher uses augmentation seed
   20261120, and the single generation used cycle 31.
9. **The in-trainer `validation_f1` is not the plain decode.** It traces with the checkpoint's invalid-seed
   threshold `None` (no gating), on the fixed val cache, single crop at a time. Select with `eval_tracer.py`.
10. **The serial `cache_frozen_outputs.py` takes ~44 min for 4,540 crops**, because single-threaded npz
    compression and decoding of 100+ MP source images dominate. The refreshed generator with 12 CPU workers takes
    6.5 min.
11. **`--init-checkpoint` starts a fresh optimizer.** `MODELS/tracer.pt` also carries its training_state (AdamW
    moments). Resuming from it with `--resume` was not tried: its stored training signature has other paths and
    seed 0.
12. **Do not `pkill -f` with a pattern that appears in your own shell command:** it kills that shell. Kill by PID.
