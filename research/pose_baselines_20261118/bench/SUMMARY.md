# Common speed benchmark, base versions: arm tracing on the 478 val crops

Base version = one trained model's own weights, each network run once per crop (no test-time augmentation,
no ensembles or weight soups, one input scale). Multi-pass variants are not reported.

Machine: RunPod pod pose-b, one NVIDIA RTX A5000 24 GB (driver 595.112.07, CUDA 13.2 driver API); container
CPU quota 7.65 CPUs (cgroup v1 cfs_quota 765000 / period 100000; 96 host CPUs visible).
Protocol: `harness/run_predictor.py --bench` unchanged (images decoded into RAM first; per batch the clock runs
from the list of uint8 arrays to the returned polylines, `torch.cuda.synchronize()` before stopping; 20 warm-up
crops discarded), driven by `bench_wrap.py`, which only adds peak-memory bookkeeping. Before every run
nvidia-smi showed no compute process and < 100 MiB used (saved in each JSON as `gpu_before`).
Each configuration ran twice; run order and deviations in the notes below. Raw JSONs: `<key>_base_rep<N>.json`.

crops/s = mean of the two repeats. Best = highest mean crops/s over batch sizes. Latency = per-crop wall
time at batch 1 (mean of the repeats' p50 and p90). Peak GPU memory = `torch.cuda.max_memory_allocated`
over the whole run (max of the repeats); in brackets the nvidia-smi device peak (sampled every 200 ms,
includes CUDA context and allocator cache).

| method | precision | crops timed | b1 | b4 | b8 | b16 | b32 | best crops/s (batch) | b1 latency p50 / p90 (ms) | peak GPU mem MiB [smi] | val F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours (published: Hydra + GRU tracer) | fp32 (reference code) | 478 | 7.41 | 11.88 | 13.23 | 14.29 | 13.53 | 14.29 (16) | 122.9 / 188.4 | 3150 [4859] | 0.8012 |
| YOLO26s-pose (e012) | fp16 (ultralytics half) | 478 | 51.02 | 67.37 | 65.28 | 67.16 | 75.76 | 75.76 (32) | 16.9 / 28.3 | 1075 [2521] | 0.7993 |
| Keypoint R-CNN (e15) | fp16 autocast (AMP) | 478 | 21.95 | 26.84 | 27.43 | 27.73 | 27.54 | 27.73 (16) | 45.4 / 48.8 | 1676 [4213] | 0.8058 |
| SLEAP top-down (n4 centroid + n4 CI) | fp32 | 478 | 4.97 | 7.38 | 7.23 | 7.49 | 7.85 | 7.85 (32) | 199.5 / 249.0 | 5808 [11117] | 0.7881 |
| DeepLabCut DEKR-W32 (snapshot-040) | fp32 | 478 | 8.94 | 28.62 | 40.06 | 52.13 | 49.01 | 52.13 (16) | 102.5 / 148.9 | 2196 [5383] | 0.7929 |
| Arm instance segmentation, YOLO26s-seg (e012) | fp16 (ultralytics half) | 478 | 38.60 | 35.90 | 36.11 | 36.53 | 36.00 | 38.60 (1) | 24.0 / 34.8 | 2266 [3165] | 0.7824 |
| Classical pixel cascade + trace classifier (CPU) | fp64/fp32 on CPU | 120 | 0.15 | 0.18 | 0.32 | 0.27 | 0.28 | 0.32 (8) | 6663.0 / 7365.3 | none (CPU) | 0.5628 |

## Per-repeat crops/s (rep1 / rep2)

| method | b1 | b4 | b8 | b16 | b32 | load s | failed batch sizes |
|---|---|---|---|---|---|---|---|
| Ours (published: Hydra + GRU tracer) | 7.19 / 7.63 | 11.97 / 11.79 | 13.28 / 13.19 | 14.39 / 14.19 | 13.79 / 13.27 | 7.48 / 6.68 | none |
| YOLO26s-pose (e012) | 51.95 / 50.09 | 68.01 / 66.73 | 73.02 / 57.55 | 74.99 / 59.34 | 76.19 / 75.33 | 4.96 / 5.7 | none |
| Keypoint R-CNN (e15) | 22.47 / 21.42 | 27.04 / 26.65 | 27.61 / 27.25 | 27.87 / 27.59 | 27.76 / 27.31 | 2.74 / 3.6 | none |
| SLEAP top-down (n4 centroid + n4 CI) | 4.99 / 4.95 | 7.41 / 7.36 | 7.21 / 7.26 | 7.48 / 7.50 | 7.81 / 7.89 | 5.17 / 5.87 | none |
| DeepLabCut DEKR-W32 (snapshot-040) | 8.63 / 9.24 | 28.38 / 28.86 | 38.84 / 41.29 | 52.66 / 51.60 | 45.51 / 52.51 | 6.68 / 6.61 | none |
| Arm instance segmentation, YOLO26s-seg (e012) | 37.89 / 39.31 | 35.20 / 36.59 | 35.26 / 36.95 | 36.13 / 36.92 | 35.39 / 36.60 | 0.66 / 0.86 | none |
| Classical pixel cascade + trace classifier (CPU) | 0.17 / 0.13 | 0.19 / 0.18 | 0.32 / 0.31 | 0.27 / 0.27 | 0.28 / 0.27 | 3.99 / 3.66 | none |

Val F1 (base version, pooled, `harness/score.py`) sources:

- Ours (published: Hydra + GRU tracer): given (published pipeline, val)
- YOLO26s-pose (e012): methods/yolo_pose/final/val_metrics_base.json
- Keypoint R-CNN (e15): methods/keypoint_rcnn/final/val_metrics_base.json
- SLEAP top-down (n4 centroid + n4 CI): methods/sleap/final/val_metrics_base.json
- DeepLabCut DEKR-W32 (snapshot-040): methods/dlc/final/val_metrics_base.json
- Arm instance segmentation, YOLO26s-seg (e012): methods/armseg/final/val_metrics_base.json
- Classical pixel cascade + trace classifier (CPU): methods/classical/final/val_metrics_base.json

## Notes and deviations (base-version benchmark, 2026-11-19)

- **What ran.** Each method's own `final/predictor.py` (SLEAP: `predictor_single.py`, which imports the frozen
  `predictor.py` unchanged) with a copy of `final/config_base.json` in which only paths were rewritten from
  `/workspace/pb/methods/<key>/final/` (or relative `methods/<key>/final/`, or yolo_pose's `weights_base/...`) to
  `/workspace/pb/bench/<key>/final/` (`/workspace/pb/bench/cfg/<key>__base.json`). Ours: `harness/ours_predictor.py`
  with `harness/ours_pod.json` (fp32 reference code), venv `/workspace/pb/bench/ours/venv` (system torch
  2.8.0.dev20250319+cu128 via `--system-site-packages`). Before timing, a 3-crop smoke test of every base predictor
  on the pod gave arm counts identical to that method's `final/val_preds_base.json`.
- **Run order.** Phase A: ours, yolo_pose, keypoint_rcnn, sleap, dlc (rep1), classical (rep1), dlc, sleap,
  keypoint_rcnn, yolo_pose, ours (rep2). Phase B: armseg (rep1), classical (rep2), armseg (rep2). Every method's two
  repeats are separated by other runs. armseg was moved to a second phase because the pod disk (100 GB, ~7 GB free)
  could not hold its torch 2.8.0 environment together with the others (see below).
- **Environments.** Installed with each method's `setup_env.sh` into `/workspace/pb/bench/<key>/venv`
  (yolo_pose, keypoint_rcnn, dlc, armseg new; sleap and classical reused from the earlier benchmark session, built
  with the same scripts, path-only edits). One deviation for all four new installs: `UV_LINK_MODE=hardlink`
  (uv had copied files out of its cache and filled the disk on the first attempt); armseg also used its own uv cache
  directory (`UV_CACHE_DIR=/workspace/pb/bench/uvcache_armseg`). These change where files are placed, not which
  package versions are installed (each script's version assertions passed; `pip freeze` of every venv in
  `pod_out_base/logs/<key>_base_venv_freeze.txt`). yolo_pose ran its exact torch 2.15.0+cu132 environment (host
  driver 595.112.07 >= 580). After phase A, the keypoint_rcnn and dlc venvs, the uv cache entries their installs had
  added, and the pod copies of their weights were removed to make room for armseg; nothing else was removed.
- **Precision modes** are each base config's own: yolo_pose and armseg fp16 (ultralytics `half`), keypoint_rcnn
  float16 autocast (`amp: true`), SLEAP, DLC and ours fp32, classical fp64/fp32 on the CPU.
- **Classical (CPU).** `--device cpu`, no GPU use by the method, `--bench-crops 120` (it runs below 2 crops/s).
  Container CPU quota 7.65 CPUs (cgroup v1). The predictor's `workers/threads: auto` reads only a cgroup v2 quota
  (`/sys/fs/cgroup/cpu.max`, absent here), so it started 16 workers on the 7.65-CPU quota (its own cap,
  `max_cpus` 16); not changed, since only paths were to be edited. Its numbers are therefore for an oversubscribed
  7.65-CPU container, not for 16 dedicated cores.
- **Shared host.** The pod's loadavg (host-wide, 96 CPUs) was 6-18 during the runs; CPU-side work of every method
  competes with other tenants, which is the likely cause of single-batch-size dips (e.g. yolo_pose rep2 at b8/b16).
  An unidentified process outside this container briefly allocated 213 MiB on the GPU (0-2% utilisation, ~12 s) at
  the full and half hour (seen at 19:00, 21:30, 22:00 UTC in the nvidia-smi traces). No GPU run overlapped these
  times (all GPU runs lie inside 21:09-21:24, 22:09-22:29 and 23:18-23:20 UTC); the blips fell inside classical's CPU runs.
- **Earlier session.** An earlier benchmark list (frozen and single-pass non-base configurations, tmux `bench5`) was
  still running on pose-b when this one started; the base runs were held until it finished (21:09 UTC) and nothing
  overlapped any base measurement. Its results (`SUMMARY_nonbase_previous.md`, `*__r[12].json`) are not base
  versions and are not reported here.
- **Failed batch sizes:** none (every method ran batch 1, 4, 8, 16 and 32 in both repeats).
- **Pod disk afterwards.** The armseg venv and its uv cache were removed after its second repeat (pod back to
  7.5 GB free); yolo_pose, sleap, classical and ours venvs remain under `/workspace/pb/bench/`.
- **Test split:** not used.

## Ours via the optimized inference package (added 2026-11-19)

Same model and one pass per crop as the "Ours" row above (hydra.pt `aa056f93…` + tracer.pt `e6c15060…`, invalid-seed
threshold 0.6), but run through the released inference path, deepstarnoodles-inference 0.5.0.dev14 (git archive of
commit 8885ead), with that package's fastest single-process crop settings, so the comparison with the baselines'
optimized (mostly fp16) inference is like for like. Predictor `harness/ours_fast_predictor.py`, config
`harness/ours_fast_pod.json`; same protocol (`bench_one.sh` -> `bench_wrap.py` -> unchanged `run_predictor.py --bench`,
idle-GPU check, 2 repeats). Raw JSONs: `ours_fast_base_rep<N>.json`; logs and notes in `ours_fast/`.

| method | precision | crops timed | b1 | b4 | b8 | b16 | b32 | best crops/s (batch) | b1 latency p50 / p90 (ms) | peak GPU mem MiB [smi] | val F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, optimized package (Hydra + GRU tracer, 0.5.0.dev14) | fp16 autocast, fp16 weights (Hydra); fp32 GRU | 478 | 56.44 | 56.66 | 57.30 | 57.16 | 56.77 | 57.30 (8) | 17.2 / 20.6 | 349 [995] | 0.8015 |

| method | b1 | b4 | b8 | b16 | b32 | load s | failed batch sizes |
|---|---|---|---|---|---|---|---|
| Ours, optimized package | 55.70 / 57.18 | 56.41 / 56.90 | 57.16 / 57.45 | 56.72 / 57.59 | 56.57 / 56.96 | 24.87 / 22.27 | none |

Val (harness/score.py, `ours_fast/val_metrics_base.json`): P 0.8200, R 0.7838, F1 0.8015 (TP 3763, FP 826, FN 1038),
group-macro F1 0.7518, F1 by arm count 0.693 / 0.762 / 0.908 (3-7 / 8-12 / 13+), median Chamfer 2.72 px. The fp32
reference code gave 0.8195 / 0.7838 / 0.8012: identical recall, three fewer false positives (fp16/compiled rounding).

- **Settings** (README "Annotate videos" / docs/options.md "Fastest configuration", crop part only; no StarSeg, crops
  are given): crop batch 1, Hydra minimal output, `--hydra-fp16-weights` (Conv/Linear weights stored fp16, run under
  float16 autocast, the package default precision), `--hydra-compile` (torch.compile, fixed kernel configs) +
  `--hydra-execution graph` (CUDA-graph replay), `--gru-execution graph --gru-check-interval 1 --gru-compile
  --gru-graph-first-step` (fixed walker slots, compiled step, CUDA graphs per walker count, device-side peak/seed
  extraction), `--gpu-crops` equivalent (uint8 crop uploaded and scaled on the GPU with the package's own lookup table;
  at 512 px no resize, byte-identical to the CPU path). The package keeps crop batches at one (larger crop batches
  fail its output-parity gate), so `predict()` processes the crops of each call one after another; this is why
  crops/s is flat across harness batch sizes.
- **Rejected for one process:** `--cuda-blocking-sync` (part of the package's multi-process selection) halved
  single-process speed in a screen (b1 25.9 / 28.4 vs 53.4 / 56.7 crops/s; `ours_fast/pod_logs/screen.log`), so it is off.
- **Compilation excluded from timing.** `Predictor.__init__` compiles Hydra and captures its graph on a synthetic
  crop, and captures/compiles the GRU graphs for walker counts 1-80 on synthetic walkers (otherwise capture is lazy,
  at the first crop with a new walker count). Checked: no further GRU capture and no eager Hydra call happened over all
  478 val crops (`captures_after_val` 80 = after prewarm, 1 Hydra capture, 0 evictions). One-time cost: cold
  Inductor cache 22.1 s Hydra compile + capture and 33.0 s GRU compile + 80 captures (first run on the pod);
  with the warm on-disk cache (the timed runs) 5.2 / 12.3 s, inside `load s` (24.9 / 22.3 s, vs 7.5 / 6.7 s for the
  reference code).
- **Peak memory caveat.** `torch.cuda.max_memory_allocated` (349 MiB) is reached while loading, when Hydra's fp32
  weights are on the GPU before the fp16 cast (276 MiB in every timed phase). It does not see activation memory inside
  CUDA-graph private pools, so it understates the working set more than for eager methods; `max_memory_reserved` was
  628 MiB, and the nvidia-smi device peak (incl. CUDA context) 995 MiB, vs 4859 MiB for the reference code.
- **Environment:** venv `/workspace/pb/bench/ours_fast/venv`, Python 3.11.11, torch 2.8.0+cu128, torchvision 0.23.0,
  triton 3.4.0, then the package's `constraints-cuda128.txt` + `requirements-runtime.txt` pins (numpy 2.2.6,
  opencv-python 4.11.0.86, ultralytics 8.4.51, ...); `uv` with `UV_LINK_MODE=hardlink` and its own cache (removed after
  install; `ours_fast/pod_logs/venv_freeze.txt`). Inductor/Triton caches in `/workspace/pb/bench/ours_fast/cache`.
- **Run order / GPU state:** rep1 23:38:50 UTC, test-split predictions, rep2 23:40:48 UTC, complexity, then the
  multi-process note below; nvidia-smi before each timed run: no compute process, 1 MiB used (`gpu_before` in each
  JSON). Neither repeat overlapped a :00/:30 external GPU blip. The other methods were timed earlier the same evening;
  this row was not interleaved with them.
- **Compute:** `complexity/ours_fast_base.json` reports 0.17 GFLOPs/crop because FlopCounterMode cannot see the
  CUDA-graph replays; the same predictor run eagerly (graphs and compilation off, fixed slots) counts 262.46
  GFLOPs/crop (reference code 259.33; the fixed-slot GRU keeps finished walkers stepping). Parameters 91.08 M, same weights.
- **Multi-process note (not in the table).** The package's production mode is several resident processes on one GPU
  under CUDA MPS (`serve-videos --processes 6-10`, `archive --archive-processes 8`). Same predictor, N processes,
  round-robin shards of the 478 val crops x 3 passes at batch 1, synchronized start (`ours_fast/mp_bench.py`, results
  in `ours_fast/multiprocess/`), MPS daemon started for the test and stopped afterwards: 1 proc 55.05, 2 procs 75.26,
  4 procs 86.05 / 86.94, 6 procs 89.96, 8 procs 89.14 / 89.32 crops/s; 4 procs without MPS 62.46. About 1.6x the
  single-process rate on this A5000 with its 7.65-CPU container quota. Single observations, not the common protocol.
- **Test split:** predictions only, `ours_fast/test_preds_base.json` (553 uids, 5527 arms), not scored.
