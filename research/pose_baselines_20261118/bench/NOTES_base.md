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
