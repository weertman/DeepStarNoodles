#!/usr/bin/env python
"""Round 8: polyline voting (the keypoint analogue of box voting), swept on saved fused raw val detections.

Finding (e10 TTA4, code/nms_sweep.py + diagnosis): 332 of 1,150 missed GT arms have a candidate within 8 px that
the polyline NMS removed because a higher-scored near-duplicate (median 3.6 px away) was kept, and the kept one
sits just outside 8 px.  Voting replaces every kept arm by the score-weighted mean (keypoint-wise, base->tip) of
itself and the candidates with score >= floor within v px (mean symmetric NN distance) that are nearest to it.
val only.     python vote_sweep.py raw_t4v3.pt [--procs 8]
"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nms_sweep as N  # noqa: E402
from deepstarnoodles.evaluate_decode import _resample_polyline, chamfer  # noqa: E402


def vote(kp, s, M, sel, v, floor, pw=1.0):
    """kp (n, K, 2) sorted by score; sel kept indices; returns voted (len(sel), K, 2)."""
    if v <= 0 or not len(sel):
        return kp[sel]
    D = M["mean"][:, sel]                                     # n, len(sel)
    near = D.argmin(1); dmin = D.min(1)
    out = []
    for a, i in enumerate(sel):
        mem = np.where((near == a) & (dmin < v) & (s >= floor))[0]
        mem = np.union1d(mem, [i])
        w = s[mem] ** pw
        out.append((kp[mem] * w[:, None, None]).sum(0) / w.sum())
    return np.stack(out)


def run(args):
    d, gts, thr, crit, p1, p2, v, floor, pw = args
    s = d["scores"]; keep = np.where(s >= min(floor, thr))[0]; keep = keep[np.argsort(-s[keep])]
    gt = [np.asarray(g, np.float32) for g in gts]
    if not len(keep):
        return np.array([0, 0, len(gt)])
    kp = d["keypoints"][keep][..., :2].astype(np.float64); sc = s[keep]
    M = N.pair_metrics(kp)
    sel = N.select(dict(s=sc, M=M), thr, crit, p1, p2)
    V = vote(kp, sc, M, sel, v, floor, pw)
    if not len(V):
        return np.array([0, 0, len(gt)])
    C = np.array([[chamfer(_resample_polyline(p.astype(np.float32), spacing=2.0), g) for g in gt] for p in V]).reshape(len(V), len(gt))
    tp = N.match(C, list(range(len(V))))
    return np.array([tp, len(V) - tp, len(gt) - tp])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("raw"); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--grid", default="0.8,mean,9,0;")
    ap.add_argument("--v", default="0,3,5,7,9"); ap.add_argument("--floor", default="0.4,0.6,0.8"); ap.add_argument("--pw", default="1")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = N.load_rows(N.PB / "data", "val"); RAW = torch.load(a.raw, weights_only=False)
    bases = [x.split(",") for x in a.grid.split(";") if x]
    res = []
    with Pool(a.procs) as pool:
        for b in bases:
            thr, crit, p1, p2 = float(b[0]), b[1], float(b[2]), float(b[3])
            for v in [float(x) for x in a.v.split(",")]:
                for fl in ([float(x) for x in a.floor.split(",")] if v > 0 else [thr]):
                    for pw in [float(x) for x in a.pw.split(",")]:
                        per = pool.map(run, [(d, r["arms_gt"], thr, crit, p1, p2, v, fl, pw) for d, r in zip(RAW, rows)], chunksize=8)
                        tot = np.sum(per, 0); g = {}
                        for x, r in zip(per, rows):
                            g.setdefault(r["split_group_id"], np.zeros(3)); g[r["split_group_id"]] += x
                        p, rr, f = N.prf(*tot)
                        o = dict(thr=thr, crit=crit, p1=p1, v=v, floor=fl, pw=pw, p=round(p, 4), r=round(rr, 4), f1=round(f, 4),
                                 gf1=round(float(np.mean([N.prf(*x)[2] for x in g.values()])), 4))
                        res.append(o); print(json.dumps(o), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=0))
