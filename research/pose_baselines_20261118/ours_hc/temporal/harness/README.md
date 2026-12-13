# Temporal evaluation harness (2026-11-26)

Two questions for any method: is it more stable over time, and is it still accurate?
Python: `$PY` (written `PY` below). Run everything from this folder.

## Evaluate a method

```
PY evaluate.py --method NAME --preds_pseudo P.json --preds_clips DIR [--ref h9] [--out results/NAME/metrics.json]
```
* `P.json`: `{uid: [polyline, ...]}` for every uid in `pseudo/labels.jsonl` (5120 frames, e.g. `s012_07`).
  Polylines are lists of `[x, y]` in that frame's 512-px crop pixels, either direction.
  An entry may also be `{"arms": [...], "ids": [...]}` with one integer track id per arm. This turns on `idsw_own`.
* `DIR/<clip>.json`: the same format for any subset of the clips (uids from the clip's `frames.jsonl`, detected frames only).
* The reference predictions come from `cache/<ref>/`. Every difference from the reference has a paired bootstrap 95% CI.
  On the pseudo-video, the bootstrap clusters are val `split_group_id`. On the clips, they are blocks of 20 (flip) or
  30 (sleepy) transitions.
* The script prints one summary line, ending in `ACCURACY ok|LOSS(...)` and `STABILITY better|worse|mixed|same`.
  `LOSS` means pseudo F1@8 or F1@4 fell by more than 0.005 with a CI that excludes 0. The full metrics are in the json.

## Write a temporal post-processor (no network re-runs)

```python
# cand.py
def process(frames, ctx, **kwargs):          # one call per unit: a 32-frame pseudo sequence or a whole clip
    return [f['polys'] for f in frames]       # per frame: list of (n,2) arrays, or {'arms': [...], 'ids': [...]}
```
```
PY run_postproc.py --module cand.py[:process] --name NAME [--base h9|d4|yolo_pose] [--internals] [--kwargs '{"a":1}'] [--nproc 8]
```
This writes `results/NAME/{preds_pseudo.json, preds_clips/, metrics.json, run.json}`.
You can also iterate over the units directly: `from api import iter_units, curves, basis` (see `api.py`).
* `ctx` = `{kind: 'pseudo'|'clip', name, dt (s), base, n_frames}`
* `frames[t]` = `{uid, t, time_s, image (abs path), crop {left, top, side}, polys}`.
  With `--internals` (h9/d4 only), each frame also carries `ctrl (64,10,2)`, `score`, `keep_tau`, `keep`, `supp_by`, `rank`,
  `anc`, `hv`, `ptype`, `nms_m (64,64)`, `anchor_logit`, `tip_logit`, `support`, `centreline (64,64, stride 8)`.
  `curves(frame, n)` turns all 64 proposals into polylines.
* The pseudo `crop` is a synthetic detector box with the same meaning as on the clips:
  source px = left/top + u·side/512. The animal's own rotation, drift and bend are hidden.
* No ground truth is reachable through the API.
* `examples/identity.py` is the self-test: it must give a summary identical to the reference.
* `examples/retau.py` is a guardrail demo: raising tau drops arms, and the harness must flag `LOSS`.

## Data
* `pseudo/`: 160 sequences × 32 frames built from val crops, seed 20261126. Made by `build_pseudo.py`; its docstring has the full
  scene and nuisance model. `labels.jsonl` holds the GT per frame in frame px, plus `M` (canonical→frame affine without bend),
  `phi` (bend), `crop`, `regime` (rest / move) and `stratum`.
* `pseudo_clean0/`: frame 0 of every sequence, rendered losslessly with no nuisances. It checks the renderer.
* `pseudo_k{0,0.5,2}_rest/`: the 82 rest sequences at other nuisance strengths, for calibration.
* Clips: `flip_i2` and `sleepy_t04A` are the approved clips, read in place from `viz/clips/`.
  The `clips/` folder holds 4 extra clips from `extract_clips.py`: `flip_i3_R1W1`, `flip_i9_R3W1`, `sleepy_t04B` and `sleepy_t06C`.
  They are INTERNAL ONLY: the animals' health is not confirmed, so never render or show them. Their provenance is in each `source.json`.
* `cache/<method>/`: model outputs per frame.
  * `{val,pseudo,pseudo_clean0,pseudo_k*_rest}_preds.json`
  * `clips/<clip>.json`
  * h9/d4 only: internals in `*_internals.npz` (`cache_models.py`)
  * The wrapper `diag_predictor_snapshot.py` is a frozen copy of `../diagnose/diag_predictor.py`.
  * yolo_pose uses `config_base.json`: one model, one pass, the same setup as the paper's `preds_base`.
* `validate.py` writes `results/validation.{txt,json}`. That covers the renderer check, pseudo-video vs real-clip instability,
  strength sensitivity and whether the stability rankings agree.
