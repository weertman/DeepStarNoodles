#!/usr/bin/env python3
"""union_preds.py <primary.json> <secondary.json> <sep_px>: add secondary arms farther than sep_px (sym. Chamfer)
from every primary arm; print the replicated score (diagnostic for ensembling bottom-up with top-down)."""
import json, sys
import numpy as np
sys.path.insert(0, "/workspace/pb/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms
sys.path.insert(0, "/workspace/pb/methods/sleap/code")
from predictor import _resample, _sym_chamfer
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
A = json.load(open(sys.argv[1])); Bp = json.load(open(sys.argv[2]))
for sep in [float(x) for x in sys.argv[3].split(",")]:
    tot = np.zeros(3); added = 0
    for r in rows:
        a = [np.asarray(p, np.float32) for p in A[r["uid"]] if len(p) >= 2]
        ra = [_resample(np.asarray(p, float)) for p in a]
        for q in Bp[r["uid"]]:
            q = np.asarray(q, np.float32)
            if len(q) < 2: continue
            rq = _resample(q.astype(float))
            if all(_sym_chamfer(rq, x) > sep for x in ra):
                a.append(q); ra.append(rq); added += 1
        m = match_arms(a, [np.asarray(g, np.float32) for g in r["arms_gt"]], 8.0); tot += [m["tp"], m["fp"], m["fn"]]
    print(sep, "added", added, "P", round(tot[0] / (tot[0] + tot[1]), 4), "R", round(tot[0] / (tot[0] + tot[2]), 4), "F1", round(2 * tot[0] / (2 * tot[0] + tot[1] + tot[2]), 4))
