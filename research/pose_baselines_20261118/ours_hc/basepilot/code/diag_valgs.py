"""DIAGNOSTIC ONLY (as diag_valring.py): A ep80 val preds scored vs an in-memory val copy refined with ring2 + group shrink."""
import json, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from geom import B, crop_geometry, ring_ok, refine_arm, apply_shift
from refine import gt_of
rows = [json.loads(l) for l in open(B / "data/val.jsonl")]; offs = json.load(open(sys.argv[2]))
d = json.load(open(sys.argv[1])); tols = (2, 3, 4, 6, 8); tot = np.zeros((5, 3)); tot0 = np.zeros((5, 3))
for r in rows:
    gts = [np.asarray(g, float) for g in r["arms_gt"]]; G0 = gts
    if len(r["arms_raw"]) >= 4:
        g = crop_geometry(r)
        if ring_ok(g)[0]:
            coef = g["coef"].copy(); coef[0] += offs.get(r["uid"], 0.0); gts = []
            for arm, g0 in zip(g["arms"], r["arms_gt"]):
                s = refine_arm(arm, g["c"], coef)
                gts.append(np.asarray(g0, float) if s is None or abs(s) < 0.05 else np.asarray(gt_of(apply_shift(arm, s)), float))
    dec = [np.asarray(x, float).reshape(-1, 2) for x in d[r["uid"]]]; dec = [x for x in dec if len(x) >= 2]
    tot += np.array(hc._match(dec, gts, tols)); tot0 += np.array(hc._match(dec, G0, tols))
for name, T in (("human", tot0), ("ring2+groupshrink copy", tot)):
    print(name, {f"f1_{t}": round(2 * tp / max(2 * tp + fp + fn, 1), 4) for t, (tp, fp, fn) in zip(tols, T)})
