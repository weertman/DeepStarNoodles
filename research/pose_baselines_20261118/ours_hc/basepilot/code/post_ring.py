#!/usr/bin/env python3
"""Post-processing test (single checkpoint, deterministic, no TTA): snap each PREDICTED arm's start onto a robust ring
fitted to the crop's predicted starts (same geometry as the label refinement), optionally only part-way (alpha), then
score on val with the human labels.  python post_ring.py preds.json out.json"""
import json, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from geom import crop_geometry, ring_ok, refine_arm, apply_shift
d = json.load(open(sys.argv[1]))
def snap(preds, alpha=1.0, guard=True, max_move=12.0):
    out = {}
    for u, arms in preds.items():
        arms = [np.asarray(a, float).reshape(-1, 2) for a in arms if len(a) >= 2]
        if len(arms) < 4: out[u] = arms; continue
        g = crop_geometry({"arms_raw": arms, "landmarks": {}})
        if guard and not ring_ok(g)[0]: out[u] = arms; continue
        new = []
        for a in arms:
            s = refine_arm(a, g["c"], g["coef"], max_move=max_move)
            new.append(a if s is None or abs(s * alpha) < 0.05 else apply_shift(a, s * alpha))
        out[u] = new
    return out
res = {"none": hc.score({u: [np.asarray(a, float) for a in v] for u, v in d.items()}, tols=(2, 3, 4, 6, 8))}
for alpha in (0.5, 1.0):
    for guard in (True, False):
        res[f"alpha{alpha}_guard{int(guard)}"] = hc.score(snap(d, alpha, guard), tols=(2, 3, 4, 6, 8))
for k, v in res.items(): print(k, {t: v[t] for t in ("f1_2", "f1_3", "f1_4", "f1_6", "f1_8")})
json.dump(res, open(sys.argv[2], "w"), indent=1)
