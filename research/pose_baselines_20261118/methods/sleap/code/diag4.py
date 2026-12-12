#!/usr/bin/env python3
"""Round-4 failure breakdown of a val preds.json: recall by GT length (fine bins), FN/FP categories.
    python diag4.py preds.json
"""
import json, sys
import numpy as np
sys.path.insert(0, "/workspace/pb/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms
from matplotlib.path import Path as MP
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
pred = json.load(open(sys.argv[1]))
L = lambda a: float(np.linalg.norm(np.diff(np.asarray(a), axis=0), axis=1).sum()) if len(a) > 1 else 0.0
def chamf(a, b):
    d = np.linalg.norm(a[:, None] - b[None], axis=-1); return 0.5 * (d.min(1).mean() + d.min(0).mean())
bins = [0, 30, 50, 75, 100, 150, 200, 250, 1000]
hit = np.zeros(len(bins) - 1); tot = np.zeros(len(bins) - 1)
fpcat = {"dup_of_matched": 0, "near_unmatched_gt": 0, "in_ignore": 0, "other": 0}
fn_trunc = 0; fn_n = 0; fp_len = []
for r in rows:
    P = [np.asarray(p, np.float32) for p in pred[r["uid"]] if len(p) >= 2]; G = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    m = match_arms(P, G, 8.0)
    mp = {pi for pi, _, _ in m["matches"]}; mg = {gi for _, gi, _ in m["matches"]}
    for gi, g in enumerate(G):
        b = np.digitize(L(g), bins) - 1; tot[b] += 1; hit[b] += gi in mg
    polys = [MP(np.asarray(pg, float)) for pg in r.get("ignore", []) if len(pg) >= 3]
    for pi, p in enumerate(P):
        if pi in mp: continue
        fp_len.append(L(p))
        ds = [chamf(p, g[::2]) for g in G]
        j = int(np.argmin(ds)) if ds else -1
        if polys and np.mean([any(pp.contains_point(q) for pp in polys) for q in p]) > 0.5: fpcat["in_ignore"] += 1
        elif j >= 0 and ds[j] <= 16 and j in mg: fpcat["dup_of_matched"] += 1
        elif j >= 0 and ds[j] <= 16: fpcat["near_unmatched_gt"] += 1
        else: fpcat["other"] += 1
print("recall by GT length", {f"{bins[i]}-{bins[i+1]}": (round(hit[i] / max(1, tot[i]), 3), int(tot[i])) for i in range(len(tot))})
print("FP categories", fpcat, "FP len pct", np.percentile(fp_len, [10, 50, 90]).round(1))
