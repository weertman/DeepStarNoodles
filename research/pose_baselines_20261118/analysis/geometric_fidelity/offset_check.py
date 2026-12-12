#!/usr/bin/env python3
"""Systematic coordinate offset check: mean vector from each GT sample (20-80% arc) to its nearest trace point,
on 8-px matched pairs, per method; and mid-arm lateral error after removing a global shift."""
import json, sys
import numpy as np
sys.path.insert(0, '$DSN_REPO/CORE')
sys.path.insert(0, '$CAMPAIGN/analysis/geometric_fidelity')
from compute_geometry import METHODS, pred_path, labels_path, _resample_polyline, match_arms
out = {}
for split in ['test', 'val']:
    rows = [json.loads(l) for l in open(labels_path(split))]
    res = {}
    for m in METHODS:
        P = json.load(open(pred_path(m, split)))
        vecs = []; pairs = []
        for r in rows:
            gts = [np.asarray(g, np.float32) for g in r['arms_gt']]
            dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in P[r['uid']]]
            dec = [d for d in dec if len(d) >= 2]
            for i, j, c in match_arms(dec, gts, 8.0)['matches']:
                G = gts[j].astype(np.float64); D = _resample_polyline(dec[i], 0.25).astype(np.float64)
                cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=1))]); u = cum / cum[-1]
                g = G[(u >= .2) & (u <= .8)]
                if len(g) == 0: continue
                nn = D[np.linalg.norm(g[:, None] - D[None], axis=-1).argmin(1)]
                vecs.append(nn - g); pairs.append((g, D))
        V = np.concatenate(vecs); mu = V.mean(0)
        base = np.mean([np.linalg.norm(g[:, None] - D[None], axis=-1).min(1).mean() for g, D in pairs])
        sh = np.mean([np.linalg.norm(g[:, None] - (D - mu)[None], axis=-1).min(1).mean() for g, D in pairs])
        res[m] = dict(mean_offset_xy=mu.round(3).tolist(), mid_lateral=round(float(base), 3), mid_lateral_after_shift=round(float(sh), 3))
        print(split, m, res[m], flush=True)
    out[split] = res
json.dump(out, open('$CAMPAIGN/analysis/geometric_fidelity/offset_check.json', 'w'), indent=1)
