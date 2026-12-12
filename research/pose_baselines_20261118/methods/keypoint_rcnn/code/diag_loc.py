#!/usr/bin/env python
"""Where do near-miss detections (best chamfer 8-16 px) go wrong? Per-keypoint distance to the best GT arm,
length ratio, and keypoint-score profile.  val only.   python diag_loc.py runs/<exp>/val_raw_eNNN.pt [thr]"""
import os, sys
from pathlib import Path
import numpy as np
import torch
PB = Path(os.environ.get("PB", "/workspace/pb"))
sys.path.insert(0, str(PB / "core_snapshot")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepstarnoodles.evaluate_decode import _resample_polyline, chamfer  # noqa: E402
from common import load_rows, postprocess  # noqa: E402

raw = torch.load(sys.argv[1], weights_only=False); thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
rows = load_rows(PB / "data", "val")
groups = {"good": [], "near": []}
for d, r in zip(raw[::2], rows[::2]):
    gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    if not gt:
        continue
    keep = np.where(d["scores"] >= thr)[0]
    for k in keep:
        p = d["keypoints"][k][:, :2].astype(np.float32)
        cs = [chamfer(_resample_polyline(p, spacing=2.0), g) for g in gt]; j = int(np.argmin(cs)); c = cs[j]
        if c > 16:
            continue
        g = gt[j]
        dk = np.linalg.norm(p[:, None] - g[None], axis=2).min(1)                      # each keypoint -> GT
        lp = np.linalg.norm(np.diff(p, axis=0), axis=1).sum(); lg = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
        base_err = min(np.linalg.norm(p[0] - g[0]), np.linalg.norm(p[0] - g[-1]))
        tip_err = min(np.linalg.norm(p[-1] - g[-1]), np.linalg.norm(p[-1] - g[0]))
        groups["good" if c <= 8 else "near"].append((dk, lp / max(lg, 1), base_err, tip_err, d["keypoints_scores"][k], c))
for name, v in groups.items():
    if not v:
        continue
    dk = np.stack([x[0] for x in v]); ks = np.stack([x[4] for x in v])
    print(f"{name}: n={len(v)} chamfer med {np.median([x[5] for x in v]):.2f}")
    print("  kp->GT dist median by k:", np.round(np.median(dk, 0), 1).tolist())
    print("  kp->GT dist p90 by k   :", np.round(np.percentile(dk, 90, 0), 1).tolist())
    print("  kp score median by k   :", np.round(np.median(ks, 0), 1).tolist())
    lr = np.array([x[1] for x in v]); print(f"  len ratio pred/gt: p10 {np.percentile(lr,10):.2f} med {np.median(lr):.2f} p90 {np.percentile(lr,90):.2f}")
    print(f"  base err med {np.median([x[2] for x in v]):.1f}  tip err med {np.median([x[3] for x in v]):.1f}")
    print(f"  frac with max kp dev > 20 px: {np.mean(dk.max(1) > 20):.2f}")
