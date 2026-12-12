#!/usr/bin/env python3
"""For GT arms whose best prediction misses the 8 px tolerance: length ratio and where the error sits."""
import json, sys
import numpy as np
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
pred = json.load(open(sys.argv[1]))
L = lambda a: float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum())
out = []
for r in rows:
    P = [np.asarray(p, float) for p in pred[r["uid"]] if len(p) >= 2]
    for g in r["arms_gt"]:
        g = np.asarray(g, float)
        if not P: continue
        best = None
        for p in P:
            d = np.linalg.norm(g[:, None] - p[None], axis=-1)
            c = 0.5 * (d.min(1).mean() + d.min(0).mean())
            if best is None or c < best[0]: best = (c, p, d)
        c, p, d = best
        if 8 < c <= 20:
            gd = d.min(1)  # per GT point distance to pred
            n = len(gd); thirds = [gd[:n // 3].mean(), gd[n // 3:2 * n // 3].mean(), gd[2 * n // 3:].mean()]
            out.append((L(p) / max(L(g), 1), *thirds, d.min(0).mean()))
o = np.array(out)
print("near misses", len(o), "len ratio pct", np.percentile(o[:, 0], [10, 25, 50, 75, 90]).round(2))
print("GT->pred dist by GT third (base, mid, tip) median", np.median(o[:, 1:4], 0).round(1), "pred->GT median", np.median(o[:, 4]).round(1))
