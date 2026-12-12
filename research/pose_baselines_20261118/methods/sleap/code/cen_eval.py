#!/usr/bin/env python3
"""Centroid-stage diagnostics on val: precision/recall of predicted anchors vs GT anchor nodes (node index = K//2).
    python cen_eval.py <centroid_model_dir> [--k 8] [--thr 0.02,0.05,0.1,0.2] [--tol 6,10]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import resample
from scipy.optimize import linear_sum_assignment
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--k", type=int, default=8)
ap.add_argument("--anchor", type=int, default=None)
ap.add_argument("--thr", default="0.02,0.05,0.1,0.2"); ap.add_argument("--tol", default="5,10"); ap.add_argument("--bylen", type=int, default=0); ap.add_argument("--bysize", type=int, default=0)
a = ap.parse_args(); anc = a.k // 2 if a.anchor is None else a.anchor
import torch
from sleap_nn.inference.predictor import Predictor as SP
from loguru import logger; logger.disable("sleap_nn")
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
imgs = np.stack([np.asarray(Image.open("/workspace/pb/data/" + r["image"]).convert("RGB")) for r in rows])
gts = [np.array([resample(arm, a.k)[anc] for arm in r["arms_raw"]]) for r in rows]
thrs = [float(x) for x in a.thr.split(",")]
sp = SP.from_model_paths([a.model], device="cuda", batch_size=8, peak_threshold=min(thrs), max_instances=60)
pk, ps = [], []
for i in range(0, len(imgs), 8):
    for o in sp.predict(imgs[i:i + 8], make_labels=False):
        c = o.pred_centroids.detach().float().cpu().numpy(); s = o.pred_centroid_values.detach().float().cpu().numpy()
        for b in range(c.shape[0]):
            cb, sb = c[b], s[b]
            ok = np.isfinite(cb).all(1) & np.isfinite(sb); pk.append(cb[ok]); ps.append(sb[ok])
lens = [np.array([np.linalg.norm(np.diff(np.asarray(arm, float), axis=0), axis=1).sum() for arm in r["arms_raw"]]) for r in rows]
if a.bylen:
    t, tol = min(thrs), 20.0; bins = [0, 40, 70, 100, 150, 1e9]; hit = np.zeros(len(bins) - 1); tot = np.zeros(len(bins) - 1)
    for g, c, s, L in zip(gts, pk, ps, lens):
        c = c[s >= t]; ok = np.zeros(len(g), bool)
        if len(c) and len(g):
            d = np.linalg.norm(g[:, None] - c[None], axis=-1); r_, c_ = linear_sum_assignment(d); ok[r_[d[r_, c_] <= tol]] = True
        b = np.digitize(L, bins) - 1; np.add.at(tot, b, 1); np.add.at(hit, b, ok)
    print("anchor R@20 by arm length", {f"{bins[i]}-{bins[i+1]:.0f}": (round(hit[i] / max(1, tot[i]), 3), int(tot[i])) for i in range(len(tot))})
if a.bysize:  # anchor P/R at 10 and 20 px by original image size (low-res upsampled crops are recalled worst)
    t = min(thrs); sb = lambda r: 0 if max(r["orig_size"]) < 150 else 1 if max(r["orig_size"]) < 300 else 2 if max(r["orig_size"]) < 600 else 3
    for tol in (10.0, 20.0):
        acc = np.zeros((4, 3))
        for r, g, c, s in zip(rows, gts, pk, ps):
            c = c[s >= t]; m = 0
            if len(c) and len(g):
                d = np.linalg.norm(g[:, None] - c[None], axis=-1); r_, c_ = linear_sum_assignment(d); m = int((d[r_, c_] <= tol).sum())
            acc[sb(r)] += [m, len(c) - m, len(g) - m]
        print("tol", tol, {n: dict(P=round(x[0] / max(1, x[0] + x[1]), 3), R=round(x[0] / max(1, x[0] + x[2]), 3), npred=int(x[0] + x[1]), ngt=int(x[0] + x[2]))
                           for n, x in zip(["<150", "<300", "<600", ">=600"], acc)})
for tol in [float(x) for x in a.tol.split(",")]:
    for t in thrs:
        tp = fp = fn = 0
        for g, c, s in zip(gts, pk, ps):
            c = c[s >= t]
            if len(c) and len(g):
                d = np.linalg.norm(g[:, None] - c[None], axis=-1); r_, c_ = linear_sum_assignment(d)
                m = int((d[r_, c_] <= tol).sum())
            else:
                m = 0
            tp += m; fp += len(c) - m; fn += len(g) - m
        print(json.dumps({"model": a.model, "tol": tol, "thr": t, "P": round(tp / max(1, tp + fp), 4), "R": round(tp / max(1, tp + fn), 4), "n_pred": tp + fp, "n_gt": tp + fn}), flush=True)
