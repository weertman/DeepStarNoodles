"""Replicated harness scoring (match_arms 8 px, pooled P/R/F1, group-macro F1) shared by the offline sweeps."""
import json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "/workspace/pb/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]


def score(preds):
    tot = np.zeros(3); groups = defaultdict(lambda: np.zeros(3))
    for r, dec in zip(rows, preds):
        gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
        dec = [np.asarray(d, np.float32) for d in dec if len(d) >= 2]
        m = match_arms(dec, gt, 8.0); v = np.array([m["tp"], m["fp"], m["fn"]], float)
        tot += v; groups[r["split_group_id"]] += v
    f = lambda t: (2 * t[0] / (2 * t[0] + t[1] + t[2])) if t[0] else 0.0
    return dict(precision=round(tot[0] / max(1, tot[0] + tot[1]), 4), recall=round(tot[0] / max(1, tot[0] + tot[2]), 4),
                f1=round(f(tot), 4), group_macro_f1=round(float(np.mean([f(g) for g in groups.values()])), 4))
