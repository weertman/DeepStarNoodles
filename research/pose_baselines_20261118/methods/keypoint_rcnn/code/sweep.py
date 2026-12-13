#!/usr/bin/env python
"""Grid-search post-processing on saved raw val detections (val only).

Fast and exact: per image, the chamfer of every candidate detection to every GT arm (the scorer's own
_resample_polyline + chamfer), the pairwise polyline distances and box IoUs are computed once; each setting
is then greedy selection + the scorer's greedy closest-first matching.  The pod has a ~7.6-core CPU quota
shared with another method, so keep --procs small.  Confirm the chosen setting with harness/score.py.

    python sweep.py runs/<exp>/val_raw_e016.pt [--out sweep.json] [--smooth 0]
"""
import argparse, itertools, json, os, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

PB = Path(os.environ.get("PB", "/workspace/pb"))
sys.path.insert(0, str(PB / "core_snapshot")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepstarnoodles.evaluate_decode import _resample_polyline, chamfer  # noqa: E402
from common import load_rows, chaikin, dense, polyline_dist  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("raw"); ap.add_argument("--out"); ap.add_argument("--procs", type=int, default=3)
ap.add_argument("--smooth", type=int, default=0); ap.add_argument("--diag", default="", help="thr,box_nms,poly_nms: FP/FN breakdown"); ap.add_argument("--min_thr", type=float, default=0.2)
ap.add_argument("--thr_grid", default="0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9")
ap.add_argument("--len_grid", default="", help="round 3: length-dependent threshold; predicted arms shorter than L px use thr_s")
ap.add_argument("--sthr_grid", default="0.3,0.4,0.5,0.6,0.7,0.8,0.9")
ap.add_argument("--fixed", default="1.0,9", help="box_nms,poly_nms for the --len_grid sweep")
a = ap.parse_args()
rows = load_rows(PB / "data", "val")
RAW = torch.load(a.raw, weights_only=False)


def iou_matrix(b):
    x0 = np.maximum(b[:, None, 0], b[None, :, 0]); y0 = np.maximum(b[:, None, 1], b[None, :, 1])
    x1 = np.minimum(b[:, None, 2], b[None, :, 2]); y1 = np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    ar = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (ar[:, None] + ar[None] - inter + 1e-9)


def cache(i):
    d, r = RAW[i], rows[i]
    keep = np.where(d["scores"] >= a.min_thr)[0]; keep = keep[np.argsort(-d["scores"][keep])]
    polys = [d["keypoints"][k][:, :2].astype(np.float64) for k in keep]
    if a.smooth:
        polys = [chaikin(p, a.smooth) for p in polys]
    gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    C = np.array([[chamfer(_resample_polyline(p.astype(np.float32), spacing=2.0), g) for g in gt] for p in polys]).reshape(len(polys), len(gt))
    dn = [dense(p) for p in polys]
    D = np.array([[polyline_dist(x, y) for y in dn] for x in dn]).reshape(len(polys), len(polys))
    L = [float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum()) for g in gt]
    PL = np.array([float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in polys])
    return dict(PL=PL, fam=r.get("source_family", "?"), s=d["scores"][keep], iou=iou_matrix(d["boxes"][keep]), C=C, D=D, n_gt=len(gt), g=r["split_group_id"], L=L)


def score(setting, caches, diag=None):
    thr, bn, pn = setting[:3]
    Ls, ts = (setting[3], setting[4]) if len(setting) > 3 else (0.0, thr)
    tot = np.zeros(3); groups = defaultdict(lambda: np.zeros(3))
    for c in caches:
        sel = []
        for i in range(len(c["s"])):                           # sorted by score
            if c["s"][i] < (ts if c["PL"][i] < Ls else thr):
                continue
            if bn < 1.0 and any(c["iou"][i, j] > bn for j in sel):
                continue
            if pn > 0 and any(c["D"][i, j] < pn for j in sel):
                continue
            sel.append(i)
        pairs = sorted((c["C"][i, j], k, j) for k, i in enumerate(sel) for j in range(c["n_gt"]))
        ud, ug, tp = set(), set(), 0
        for ch, k, j in pairs:
            if ch > 8.0 or k in ud or j in ug:
                continue
            ud.add(k); ug.add(j); tp += 1
        if diag is not None:
            for k, i in enumerate(sel):
                if k not in ud:
                    m = c["C"][i].min() if c["n_gt"] else 99
                    diag["fp_" + ("dup<8" if m <= 8 else "loc8-16" if m <= 16 else "far>16")] += 1
            for j in range(c["n_gt"]):
                if j not in ug:
                    m = min([c["C"][i, j] for i in sel] or [99])
                    lb = "<40" if c["L"][j] < 40 else "40-80" if c["L"][j] < 80 else ">=80"
                    diag["fn_len" + lb] += 1; diag["fn_" + ("taken<8" if m <= 8 else "near8-16" if m <= 16 else "missed>16")] += 1
            for j in range(c["n_gt"]):
                diag["gt_len" + ("<40" if c["L"][j] < 40 else "40-80" if c["L"][j] < 80 else ">=80")] += 1
        v = np.array([tp, len(sel) - tp, c["n_gt"] - tp], float); tot += v; groups[c["g"]] += v
        if diag is not None:
            diag.setdefault("fam", {}).setdefault(c["fam"], np.zeros(3)); diag["fam"][c["fam"]] += v
    f = lambda t: 2 * t[0] / (2 * t[0] + t[1] + t[2]) if t[0] else 0.0
    return dict(thr=thr, box_nms=bn, poly_nms=pn, short_len=Ls, short_thr=ts, smooth=a.smooth, p=tot[0] / max(1, tot[0] + tot[1]),
                r=tot[0] / max(1, tot[0] + tot[2]), f1=f(tot), gf1=float(np.mean([f(v) for v in groups.values()])))


if __name__ == "__main__":
    with Pool(a.procs) as pool:
        caches = pool.map(cache, range(len(rows)), chunksize=8)
    if a.diag:
        dg = defaultdict(int); print(score(tuple(float(x) for x in a.diag.split(",")), caches, dg)); fam = dg.pop("fam"); print(dict(dg))
        for k, v in sorted(fam.items(), key=lambda kv: -kv[1][0] - kv[1][2]):
            print(f"  family {k}: gt {int(v[0] + v[2])} P {v[0] / max(1, v[0] + v[1]):.3f} R {v[0] / max(1, v[0] + v[2]):.3f} F1 {2 * v[0] / max(1, 2 * v[0] + v[1] + v[2]):.3f}")
    grid = list(itertools.product([float(x) for x in a.thr_grid.split(",")], [0.5, 0.6, 0.7, 0.8, 1.0], [0, 5, 7, 9, 11, 13, 16]))
    if a.len_grid:
        bn, pn = (float(x) for x in a.fixed.split(","))
        grid = [(t, bn, pn, L, ts) for t in (float(x) for x in a.thr_grid.split(",")) for L in (float(x) for x in a.len_grid.split(","))
                for ts in (float(x) for x in a.sthr_grid.split(","))] + [(t, bn, pn) for t in (float(x) for x in a.thr_grid.split(","))]
    res = [score(s, caches) for s in grid]
    res.sort(key=lambda r: -r["f1"])
    for r in res[:10]:
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=0))
