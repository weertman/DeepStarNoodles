#!/usr/bin/env python3
"""ana_lowconf.py preds.json member_cache.pkl: for GT arms missed in preds, does the member have a low-score mask on them?
Reports, by GT length bucket, the score of the best-covering raw mask (>= 70% of GT points inside, IoU of mask with GT band)."""
import json, pickle, sys, numpy as np
sys.path.insert(0, "/workspace/pb/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
pred = json.load(open(sys.argv[1])); cache = pickle.load(open(sys.argv[2], "rb"))
out = {}
for r, (pk, sc) in zip(rows, cache):
    gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in pred[r["uid"]] if len(d) >= 2]
    m = match_arms(dec, gt, 8.0); mg = {j for _, j, _ in m["matches"]}
    masks = None if pk is None else np.unpackbits(pk, axis=1)[:, :512 * 512].reshape(-1, 512, 512).astype(bool)
    for j, g in enumerate(gt):
        L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
        b = "<60" if L < 60 else ("60-100" if L < 100 else ">=100")
        d = out.setdefault(b, {"tp_scores": [], "miss_best": []})
        if masks is None:
            if j not in mg: d["miss_best"].append(0.0)
            continue
        q = np.clip(np.round(g).astype(int), 0, 511)
        inside = masks[:, q[:, 1], q[:, 0]].mean(1)                # fraction of GT points in each mask
        ok = inside >= 0.7
        s = float(sc[ok].max()) if ok.any() else 0.0
        (d["tp_scores"] if j in mg else d["miss_best"]).append(s)
for b, d in out.items():
    t = np.array(d["tp_scores"]); mm = np.array(d["miss_best"])
    print(b, "TP n", len(t), "score q10/50", np.round(np.percentile(t, [10, 50]), 3) if len(t) else None,
          "| MISS n", len(mm), "no mask", int((mm == 0).sum()), "best<0.1", int(((mm > 0) & (mm < .1)).sum()),
          "0.1-0.2", int(((mm >= .1) & (mm < .2)).sum()), ">=0.2", int((mm >= .2).sum()))
