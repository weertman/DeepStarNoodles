#!/usr/bin/env python3
"""Quick failure diagnostics for a preds.json on val: counts, lengths, match chamfer histogram."""
import json, sys
import numpy as np
sys.path.insert(0, "/workspace/pb/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
pred = json.load(open(sys.argv[1]))
L = lambda a: float(np.linalg.norm(np.diff(np.asarray(a), axis=0), axis=1).sum()) if len(a) > 1 else 0.0
npred, ngt, lp, lg, npts, near = [], [], [], [], [], []
for r in rows:
    P = [np.asarray(p, np.float32) for p in pred[r["uid"]] if len(p) >= 2]; G = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    npred.append(len(P)); ngt.append(len(G)); lp += [L(p) for p in P]; lg += [L(g) for g in G]; npts += [len(p) for p in pred[r["uid"]]]
    m = match_arms(P, G, 1e9)  # loose: nearest chamfer of all pairs
    near += [c for _, _, c in m["matches"]]
near = np.array(near)
print("pred/crop", np.mean(npred), "gt/crop", np.mean(ngt), "count MAE", np.mean(np.abs(np.array(npred) - ngt)))
print("pred len pct", np.percentile(lp, [10, 50, 90]).round(1), "gt len pct", np.percentile(lg, [10, 50, 90]).round(1))
print("nodes per pred", np.bincount(npts))
print("one-to-one chamfer (no tol) pct", np.percentile(near, [25, 50, 75, 90]).round(2), "frac<=8", (near <= 8).mean().round(3), "frac 8-16", ((near > 8) & (near <= 16)).mean().round(3))
# recall by GT arm length, and what the missed GT arms look like
hit_len, miss_len, miss_near = [], [], []
def chamf(a, b):
    d = np.linalg.norm(a[:, None] - b[None], axis=-1); return 0.5 * (d.min(1).mean() + d.min(0).mean())
for r in rows:
    P = [np.asarray(p, np.float32) for p in pred[r["uid"]] if len(p) >= 2]; G = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    m = match_arms(P, G, 8.0); hit = {gi for _, gi, _ in m["matches"]} if m["matches"] and len(m["matches"][0]) == 3 else set()
    for gi, g in enumerate(G):
        if gi in hit: hit_len.append(L(g))
        else:
            miss_len.append(L(g)); miss_near.append(min([chamf(g[::2], p) for p in P], default=99))
hit_len, miss_len, miss_near = map(np.array, (hit_len, miss_len, miss_near))
for lo, hi in [(0, 50), (50, 100), (100, 150), (150, 1000)]:
    h = ((hit_len >= lo) & (hit_len < hi)).sum(); mm = ((miss_len >= lo) & (miss_len < hi)).sum()
    print(f"GT len {lo}-{hi}: recall {h / max(1, h + mm):.3f} (n={h + mm})")
print("missed GT: nearest-pred chamfer pct", np.percentile(miss_near, [25, 50, 75]).round(1), "frac no pred within 16px", (miss_near > 16).mean().round(3))
