#!/usr/bin/env python3
"""Base-end and tip-end errors of a predictions file on VAL against the untouched human labels: arms matched by the
paper matcher at 8 px (one-to-one, closest first); per matched arm the distance from the predicted curve start to the
human base (arms_raw[0]), its along-axis component (+ = distal of the human base) and the tip distance.
    python base_err.py preds.json out.json"""
import json, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
import kp
from geom import inward_dir
d = json.load(open(sys.argv[1]))
curves = {u: [np.asarray(a, float).reshape(-1, 2) for a in d.get(u, []) if len(a) >= 2] for u in kp.UIDS}
P = kp.arm_pairs(curves, 8.0)
be, ba, te = [], [], []
for ci, u in enumerate(kp.UIDS):
    for i, j, _ in P[u]:
        arm = np.asarray(kp.ROWS[ci]["arms_raw"][j], float); c = curves[u][i]
        e = c[0] - arm[0]; be.append(np.linalg.norm(e)); ba.append(float(e @ -inward_dir(arm))); te.append(np.linalg.norm(c[-1] - arm[-1]))
be, ba, te = map(np.array, (be, ba, te))
R = dict(n_matched=int(len(be)), base_err_median=float(np.median(be)), base_err_mean=float(be.mean()),
         base_within2=float((be <= 2).mean()), base_within4=float((be <= 4).mean()), base_within6=float((be <= 6).mean()),
         base_along_median=float(np.median(ba)), base_along_mean=float(ba.mean()), base_along_iqr=[float(x) for x in np.percentile(ba, [25, 75])],
         tip_err_median=float(np.median(te)), tip_within4=float((te <= 4).mean()))
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in R.items()}))
json.dump(R, open(sys.argv[2], "w"), indent=1)
