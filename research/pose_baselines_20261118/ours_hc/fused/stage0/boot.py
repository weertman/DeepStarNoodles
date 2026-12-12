#!/usr/bin/env python3
"""Paired group bootstrap on val (split_group_id, 2000 draws, seed 20261120): stage 0 vs published decode, stage-1 chain
and YOLO26s-pose base. Read-only use of other methods' val prediction files.

    python boot.py --out bootstrap_val.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--extra", nargs="*", default=[])
a = ap.parse_args()
B = hc.B
M = {"stage0": json.load(open(HERE / "val_preds.json")), "stage0_nms7": json.load(open(HERE / "val_preds_nms7.json")),
     "published": json.load(open(B / "anchor/ours_val.json")), "stage1_chain": json.load(open(B / "ours_hc/stage1/val_preds.json")),
     "yolo26s_pose": json.load(open(B / "methods/yolo_pose/final/val_preds_base.json"))}
for e in a.extra:
    k, p = e.split("="); M[k] = json.load(open(p))
rows = hc.ROWS; tols = (2, 4, 8)
cnt = {}
for k, P in M.items():
    c = []
    for r in rows:
        gt = [np.asarray(g, float) for g in r["arms_gt"]]
        dec = [np.asarray(d, float).reshape(-1, 2) for d in P.get(r["uid"], [])]; dec = [d for d in dec if len(d) >= 2]
        c.append(hc._match(dec, gt, tols))
    cnt[k] = np.array(c, float)
groups = np.array([r["split_group_id"] for r in rows]); ug = np.unique(groups); gi = [np.nonzero(groups == g)[0] for g in ug]
f1 = lambda c: 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)
rng = np.random.default_rng(20261120); draws = [np.concatenate([gi[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(2000)]
out = {"point": {k: dict(zip(map(str, tols), np.round(f1(c.sum(0)), 4).tolist())) for k, c in cnt.items()}}
for x in [k for k in M if k.startswith("stage0")]:
    for y in ("published", "stage1_chain", "yolo26s_pose"):
        d0 = f1(cnt[x].sum(0)) - f1(cnt[y].sum(0))
        ds = np.array([f1(cnt[x][ix].sum(0)) - f1(cnt[y][ix].sum(0)) for ix in draws])
        out[f"{x} - {y}"] = {str(t): dict(delta=round(float(d0[i]), 4), lo=round(float(np.percentile(ds[:, i], 2.5)), 4),
                                          hi=round(float(np.percentile(ds[:, i], 97.5)), 4)) for i, t in enumerate(tols)}
print(json.dumps(out, indent=1)); Path(a.out).write_text(json.dumps(out, indent=1))
