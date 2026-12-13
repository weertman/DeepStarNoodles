#!/usr/bin/env python3
"""ana_fn.py preds.json: for missed GT arms by length bucket, classify: no pred nearby / near-miss / covered by a pred matched elsewhere."""
import json, sys, numpy as np
sys.path.insert(0, "/workspace/pb/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
pred = json.load(open(sys.argv[1]))
def cham(a, b):
    d = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)); return 0.5 * (d.min(1).mean() + d.min(0).mean()), d.min(1).mean()
B = {}
for r in rows:
    gt = [np.asarray(g, np.float32)[::2] for g in r["arms_gt"]]
    dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in pred[r["uid"]] if len(d) >= 2]
    m = match_arms(dec, gt, 8.0)
    mg = {j for _, j, _ in m["matches"]}; md = {i for i, _, _ in m["matches"]}
    for j, g in enumerate(gt):
        L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
        b = "<60" if L < 60 else ("60-100" if L < 100 else ">=100")
        B.setdefault(b, {"tp": 0, "none": 0, "near_free": 0, "near_taken": 0, "covered_taken": 0, "covered_free": 0})
        if j in mg:
            B[b]["tp"] += 1; continue
        if not dec:
            B[b]["none"] += 1; continue
        cs = [cham(g, d) for d in dec]
        k = int(np.argmin([c[0] for c in cs])); c, one = cs[k]
        kk = int(np.argmin([c[1] for c in cs])); one_min = cs[kk][1]   # GT->pred one-sided: GT lies along some pred
        if c <= 16:
            B[b]["near_taken" if k in md else "near_free"] += 1
        elif one_min <= 6:
            B[b]["covered_taken" if kk in md else "covered_free"] += 1
        else:
            B[b]["none"] += 1
for b, v in B.items():
    print(b, v)
