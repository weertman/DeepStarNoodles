# Fusion design ledger (2026-11-20)

Design only, no training. Val and train1000 labels/caches only; no test file opened. GPU use: inference on random-weight
networks plus YOLO e012 on GPU 1 (CUDA_VISIBLE_DEVICES=1), peak 1.9 GiB allocated; CPU via taskset -c 40-51.
Nothing outside this folder was written.

| # | what | script / output | result | used for |
|---|---|---|---|---|
| D1 | complementarity by stratum: ours stage-1 final (`stage1/val_preds.json`) vs YOLO26s-pose base (`methods/yolo_pose/final/val_preds_base.json`), 8 and 4 px, paper matcher | `comp.py` → `comp.log` | union 0.836 (ours 0.771, YOLO 0.751); 410 ours-only, 314 YOLO-only; union gains similar in every stratum (length, touching, arm count, family) | errors mostly independent; do not expect union recall from one model |
| D2 | curve-code ceiling: K equal-arc points vs cubic B-spline with M control points, 1,500 val GT arms, scorer Chamfer | `repr_ceiling.py` → `repr_ceiling.log` | K12 0.35 px, K16 0.31, Bspline M10 0.31 (p95 0.43); 2-px resampling floor about 0.25 | spline M = 10 is enough |
| D3 | dense evidence at GT tip vs GT mid-arm (published Hydra cache_val, sigmoid) by outcome | `seedcov.py` → `seedcov.log` | 596 arms with tip heat < 0.1: ours R 0.225, YOLO 0.282; 70% have mid support > 0.5. YOLO-only arms: 34% tip heat < 0.2 (all arms: 17%) | mid-arm anchors instead of tip seeds |
| D4 | anchor collisions by arc fraction, train1000 labels | `anchor_stats.py` → `anchor_stats.log` | another arm's anchor within 4 px: base 12.5%, 0.5 → 0.14%, tip 0.25%; max 26 arms/crop | one heatmap peak per arm at 0.5; Q = 40 / K = 48 slots |
| D5 | params / FLOPs / network throughput of candidate designs (random init) vs YOLO26s-pose net and Hydra-B | `arch_probe.py` → `arch_probe.json` | C-Y 13.2 M / 35.0 GF / 244-306 crops/s; C-T 32.3 M / 59.5 / 185-209; A-T 35.9 / 58.3 / 178-192; B-T 29.6 / 62.0 / 185-186; Hydra-B 90.9 / 254.9 / 73-75; YOLO net 11.2 M / 303-419 (b16 fp16, shared GPU, ±30%) | size/speed table in DESIGN.md |

FLOP counter check: Hydra-B with random weights gives 254.9 GFLOPs, against 259.3 for the full published pipeline in
`complexity/ours_base.json` (the difference is the tracer).
Throughput caveat: GPU 1 was shared with another process (3-7 GiB in use, utilisation varying) during D5, so only
ratios within one run are meaningful.

Deliverable: `DESIGN.md` (three candidates, recommendation C, staged plan).
