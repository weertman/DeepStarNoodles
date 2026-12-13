"""Shape of predicted endpoint / landmark peaks at GT points: peak value and half-maximum radius (radially averaged)
for the Hydra and fused maps, against the training target sigma (base 1.5, tip 2.0, landmarks 4.0 px; HWHM = 1.177 sigma).
Output ../results/peak_shape.json"""
import json, sys, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc/keypoints/code")
import kp
G = kp.gt(); rng = np.random.default_rng(0); us = list(rng.choice(kp.UIDS, 160, replace=False)); R = {}
yy, xx = np.mgrid[-12:13, -12:13]; rr = np.hypot(xx, yy)
for src, fn in (("hydra", kp.hydra_maps), ("fused", kp.fused_maps)):
    acc = {k: dict(val=[], hwhm=[], val_at_gt=[]) for k in ("base", "tip", "butthole")}
    for u in us:
        M = fn(u)
        for k, ch in (("base", 8), ("tip", 9), ("butthole", 7)):
            pts = G[u][k] if k != "butthole" else G[u]["lm"]["butthole"]; h = M[ch]
            for x, y in pts:
                xi, yi = int(round(x)), int(round(y))
                if not (12 <= xi < 500 and 12 <= yi < 500): continue
                acc[k]["val_at_gt"].append(h[yi, xi])
                w = h[yi - 12:yi + 13, xi - 12:xi + 13]; j = np.unravel_index(np.argmax(w[8:17, 8:17]), (9, 9)); cy, cx = yi - 4 + j[0], xi - 4 + j[1]
                w = h[cy - 12:cy + 13, cx - 12:cx + 13]
                if w.shape != (25, 25): continue
                pv = w[12, 12]; prof = np.array([w[(rr >= r - 0.5) & (rr < r + 0.5)].mean() for r in range(0, 12)])
                below = np.nonzero(prof < pv / 2)[0]
                acc[k]["val"].append(pv); acc[k]["hwhm"].append(below[0] if len(below) else 12)
    R[src] = {k: {m: [round(float(np.percentile(v, q)), 3) for q in (25, 50, 75)] for m, v in a.items()} | {"n": len(a["val"])} for k, a in acc.items()}
    print(src, json.dumps(R[src]))
R["target_hwhm"] = dict(base=round(1.177 * 1.5, 2), tip=round(1.177 * 2.0, 2), butthole=round(1.177 * 4.0, 2))
json.dump(R, open(kp.KP / "results/peak_shape.json", "w"), indent=1)
