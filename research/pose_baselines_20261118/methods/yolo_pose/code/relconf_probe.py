#!/usr/bin/env python3
"""Per-crop relative threshold probe (fast evaluator, val).

Hypothesis: on hard crops (blurry starseg side views) every score of the model is lower, so a global conf threshold
drops real arms there while it is right for sharp crops. Normalising each candidate's fused score by the crop's
strongest candidates (s / ref^b, ref = mean of the top-3 fused scores) would adapt the threshold per crop.

    python relconf_probe.py --pkl runs/e011/rawviews_best_640_0.7_0.01_pad64.pkl --tta 8 --merge 6
"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import VIEWS, fuse_views
from fasteval import FastEval

ap = argparse.ArgumentParser(); ap.add_argument("--pkl", required=True); ap.add_argument("--tta", type=int, default=8)
ap.add_argument("--merge", type=float, default=6.0)
a = ap.parse_args()
pv = pickle.loads(Path(a.pkl).read_bytes())
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
FE = FastEval(rows)
idx = {v: i for i, v in enumerate(VIEWS[len(pv[0])])}
fused = [fuse_views([p[idx[v]] for v in VIEWS[a.tta]], a.merge, 0.01)[:2] for p in pv]


def ref(s, k):
    t = np.sort(s)[::-1][:k]
    return max(float(t.mean()) if len(t) else 1.0, 0.05)


for k in (1, 3, 6):
    for b in (0.0, 0.25, 0.5, 1.0):
        if b == 0 and k > 1:
            continue
        cands = [(s / ref(s, k) ** b, kp) for s, kp in fused]
        P = FE.prep(cands, 0.05)
        confs = np.round(np.arange(0.15, 0.75, 0.05), 2)
        best = max((dict(conf=float(c), dedup=dd, **FE.evaluate(P, c, dd)) for c in confs for dd in (6, 7, 8)), key=lambda x: x["f1"])
        print(f"top{k} b={b}", {kk: round(float(v), 4) for kk, v in best.items()}, flush=True)
