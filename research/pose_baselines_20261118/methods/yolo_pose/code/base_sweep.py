#!/usr/bin/env python3
"""Base-version (single pass) selection sweep on val: identity view only, one model, no TTA/ensembles.

Uses the cached raw identity-view candidates (view 0 of the rawviews pickles, raw conf 0.01, pad 64) and emulates
final/predictor.py with tta=1 exactly: the network's own conf threshold is `conf` (raw_conf = conf for one view),
then the optional per-crop relative score s / mean(top-3)^rel_b, threshold `conf`, Chamfer dedup.

    venv/bin/python code/base_sweep.py runs/e012/rawviews8_best_pad64.pkl runs/e011/rawviews_best_640_0.7_0.01_pad64.pkl ...
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fasteval import FastEval

rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
FE = FastEval(rows)


def rel(s, k=3, b=0.0):
    if b <= 0 or not len(s):
        return s
    t = np.sort(s)[::-1][:k]
    return s / max(float(t.mean()), 0.05) ** b


results = []
for pkl in sys.argv[1:]:
    pv = pickle.loads(Path(pkl).read_bytes())
    ident = [(np.asarray(p[0][0], np.float64), np.asarray(p[0][1])) for p in pv]
    for b in (0.0, 0.25, 0.5):
        best = None
        for c in np.round(np.arange(0.20, 0.66, 0.05), 2):
            cands = []
            for s, kp in ident:
                m = s >= c
                cands.append((rel(s[m], 3, b), kp[m]))
            P = FE.prep(cands, 0.0)
            for dd in (5, 6, 7, 8, 10):
                r = dict(pkl=pkl, rel_b=b, conf=float(c), dedup=dd, **{k: round(float(v), 4) for k, v in FE.evaluate(P, c, dd).items()})
                results.append(r)
                if best is None or r["f1"] > best["f1"]:
                    best = r
        print("BEST", json.dumps(best), flush=True)
Path("/workspace/pb/methods/yolo_pose/runs/base_sweep.json").write_text(json.dumps(results))
