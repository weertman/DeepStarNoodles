#!/usr/bin/env python
"""Round 8: shape-aware duplicate removal, swept on saved (fused) raw val detections.  val only.

Finding (e10, 4-view TTA): 359 of the 1,150 missed GT arms have a fused candidate with score >= 0.8 within
8 px, i.e. a correct detection above threshold was thrown away by the polyline NMS (mean symmetric NN distance
< 9 px to a higher-scored arm).  Neighbouring arms of a crowded star share the base region and only diverge
distally, so their mean distance can fall below 9 px although their tips are far apart; true duplicates are
close along the whole length.  Criteria compared here (each on K-point polylines resampled to n=24):
  mean  : symmetric mean NN distance < d                       (current rule)
  tip   : mean < d  AND  tip-to-tip distance < t
  dist  : symmetric mean NN distance of the distal halves < d
  haus  : symmetric Hausdorff (max NN) distance < h
  mean_or_dir : mean < d  OR  mean NN distance from the candidate's points to the kept arm < c (fragment on a kept arm)
Scoring is the harness rule (scorer's _resample_polyline + chamfer, greedy closest-first, 8 px).

    python nms_sweep.py raw_t4v3.pt [--out sweep.json] [--procs 4]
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
from common import load_rows, resample  # noqa: E402

N_RS = 24


def pair_metrics(kp):
    """kp (N, K, 2) -> dict of (N, N) matrices: mean, tip, base, dist(al half mean), haus."""
    P = np.stack([resample(k, N_RS) for k in kp]).astype(np.float32)      # N, n, 2
    d = np.linalg.norm(P[:, None, :, None] - P[None, :, None, :], axis=-1)   # N, N, n, n
    a = d.min(3); b = d.min(2)                                             # a: i's pts -> j, b: j's pts -> i
    mean = 0.5 * (a.mean(2) + b.mean(2)); haus = np.maximum(a.max(2), b.max(2))
    h = N_RS // 2
    dd = d[:, :, h:, h:]
    dist = 0.5 * (dd.min(3).mean(2) + dd.min(2).mean(2))
    tip = np.linalg.norm(P[:, None, -1] - P[None, :, -1], axis=-1)
    base = np.linalg.norm(P[:, None, 0] - P[None, :, 0], axis=-1)
    return dict(mean=mean, tip=tip, base=base, dist=dist, haus=haus, dir=a.mean(2))   # dir[i, j]: i's points -> j


def prep(args):
    d, gts, min_thr = args
    s = d["scores"]; keep = np.where(s >= min_thr)[0]; keep = keep[np.argsort(-s[keep])]
    kp = d["keypoints"][keep][..., :2].astype(np.float64)
    gt = [np.asarray(g, np.float32) for g in gts]
    if len(keep) == 0:
        return dict(s=np.zeros(0), C=np.zeros((0, len(gt))), M=None, ngt=len(gt))
    R = [_resample_polyline(k.astype(np.float32), spacing=2.0) for k in kp]
    C = np.array([[chamfer(r, g) for g in gt] for r in R]).reshape(len(R), len(gt))
    return dict(s=s[keep], C=C, M=pair_metrics(kp), ngt=len(gt))


def select(P, thr, crit, p1, p2):
    n = int((P["s"] >= thr).sum()); out = []
    M = P["M"]
    for i in range(n):
        dup = False
        for j in out:
            if crit == "mean":
                dup = M["mean"][i, j] < p1
            elif crit == "tip":
                dup = M["mean"][i, j] < p1 and M["tip"][i, j] < p2
            elif crit == "dist":
                dup = M["dist"][i, j] < p1
            elif crit == "haus":
                dup = M["haus"][i, j] < p1
            elif crit == "mean_or_dir":   # round 8: also drop a candidate lying along a kept arm (shorter fragment)
                dup = M["mean"][i, j] < p1 or M["dir"][i, j] < p2
            elif crit == "mean_or_haus":
                dup = M["mean"][i, j] < p1 or M["haus"][i, j] < p2
            if dup:
                break
        if not dup:
            out.append(i)
    return out


def match(C, sel, tol=8.0):
    if not len(sel) or C.shape[1] == 0:
        return 0
    sub = C[sel]; idx = np.argsort(sub, axis=None); ud, ug = set(), set(); tp = 0
    for f in idx:
        i, j = divmod(int(f), sub.shape[1])
        if sub[i, j] > tol:
            break
        if i in ud or j in ug:
            continue
        ud.add(i); ug.add(j); tp += 1
    return tp


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def evaluate(PP, rows, thr, crit, p1, p2):
    tot = np.zeros(3); groups = defaultdict(lambda: np.zeros(3))
    for P, r in zip(PP, rows):
        sel = select(P, thr, crit, p1, p2) if len(P["s"]) else []
        tp = match(P["C"], sel); v = np.array([tp, len(sel) - tp, P["ngt"] - tp])
        tot += v; groups[r["split_group_id"]] += v
    p, rr, f = prf(*tot)
    return dict(thr=thr, crit=crit, p1=p1, p2=p2, p=round(p, 4), r=round(rr, 4), f1=round(f, 4),
                gf1=round(float(np.mean([prf(*g)[2] for g in groups.values()])), 4))


def grid():
    thrs = [0.7, 0.75, 0.8, 0.85]
    g = [(t, "mean", d, 0) for t in thrs for d in (5, 6, 7, 8, 9, 10, 11)]
    g += [(t, "tip", d, tp) for t in thrs for d in (9, 11, 13, 16) for tp in (8, 12, 16, 20, 25)]
    g += [(t, "dist", d, 0) for t in thrs for d in (6, 8, 10, 12, 14)]
    g += [(t, "haus", h, 0) for t in thrs for h in (10, 14, 18, 22, 26)]
    g += [(t, "mean_or_haus", d, h) for t in thrs for d in (5, 7) for h in (14, 18, 22)]
    return g


_G = {}


def _work(cfg):
    return evaluate(_G["PP"], _G["rows"], *cfg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("raw"); ap.add_argument("--out"); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--min_thr", type=float, default=0.6)
    a = ap.parse_args()
    rows = load_rows(PB / "data", "val"); RAW = torch.load(a.raw, weights_only=False)
    with Pool(a.procs) as pool:
        PP = pool.map(prep, [(d, r["arms_gt"], a.min_thr) for d, r in zip(RAW, rows)], chunksize=8)
    _G.update(PP=PP, rows=rows)
    with Pool(a.procs) as pool:
        res = pool.map(_work, grid(), chunksize=4)
    res.sort(key=lambda x: -x["f1"])
    for crit in ("mean", "tip", "dist", "haus", "mean_or_haus"):
        b = next(x for x in res if x["crit"] == crit); print(json.dumps(b))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=0))
