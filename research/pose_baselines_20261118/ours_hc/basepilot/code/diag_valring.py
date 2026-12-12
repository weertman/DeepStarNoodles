#!/usr/bin/env python3
"""DIAGNOSTIC ONLY (never used for training, selection or any reported score): how much of the 4-px base-end mismatch is
within-crop human base scatter? Build an in-memory ring2-refined COPY of the val labels (val.jsonl is not modified) and
score existing val predictions against it and against the human labels.  python diag_valring.py preds.json [...]"""
import json, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from geom import B, crop_geometry, ring_ok, refine_arm, apply_shift
from refine import gt_of
rows = [json.loads(l) for l in open(B / "data/val.jsonl")]
ref = {}
for r in rows:
    gts = [np.asarray(g, float) for g in r["arms_gt"]]
    if len(r["arms_raw"]) >= 4:
        g = crop_geometry(r); ok, _ = ring_ok(g)
        if ok:
            gts = []
            for arm, g0 in zip(g["arms"], r["arms_gt"]):
                s = refine_arm(arm, g["c"], g["coef"])
                gts.append(np.asarray(g0, float) if s is None or abs(s) < 0.05 else np.asarray(gt_of(apply_shift(arm, s)), float))
    ref[r["uid"]] = gts
tols = (2, 3, 4, 6, 8); res = {}
for pf in sys.argv[1:]:
    d = json.load(open(pf)); out = {}
    for name, G in (("human", {r["uid"]: [np.asarray(g, float) for g in r["arms_gt"]] for r in rows}), ("ring2_copy", ref)):
        tot = np.zeros((len(tols), 3))
        for r in rows:
            dec = [np.asarray(x, float).reshape(-1, 2) for x in d[r["uid"]]]; dec = [x for x in dec if len(x) >= 2]
            tot += np.array(hc._match(dec, G[r["uid"]], tols))
        out[name] = {f"f1_{t}": round(2 * tp / max(2 * tp + fp + fn, 1), 4) for t, (tp, fp, fn) in zip(tols, tot)}
    res[pf] = out; print(pf.split("/")[-1], out)
json.dump(res, open("../results/diag_valring.json", "w"), indent=1)
