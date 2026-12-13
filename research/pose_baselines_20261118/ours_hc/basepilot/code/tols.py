#!/usr/bin/env python3
"""Paper matcher (hc.score) at 2-8 px on a harness predictions file.  python tols.py preds.json out.json"""
import sys, json, numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
d = json.load(open(sys.argv[1]))
preds = d["predictions"] if isinstance(d, dict) and "predictions" in d else d
if isinstance(preds, list):
    preds = {p["uid"]: p["arms"] for p in preds}
preds = {u: [np.asarray(a, float) for a in v] for u, v in preds.items()}
r = hc.score(preds, tols=(2, 3, 4, 5, 6, 8))
json.dump(r, open(sys.argv[2], "w"), indent=1); print({k: round(v, 4) for k, v in r.items() if k.startswith("f1")})
