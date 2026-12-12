#!/usr/bin/env python3
"""Grid over the tip-aware duplicate rule on cached 8-view raw predictions.
    python dedup_grid.py --pkl runs/e001/rawviews_best_640_0.7_0.01.pkl --tta 4 --merge 4
"""
import argparse, itertools, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import VIEWS, fuse_views
from fasteval import FastEval
ap = argparse.ArgumentParser(); ap.add_argument("--pkl", required=True); ap.add_argument("--tta", type=int, default=4)
ap.add_argument("--merge", type=float, default=4.0); ap.add_argument("--out")
a = ap.parse_args()
pv = pickle.loads(Path(a.pkl).read_bytes())
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
FE = FastEval(rows); idx = {v: i for i, v in enumerate(VIEWS[8])}
fused = [fuse_views([p[idx[v]] for v in VIEWS[a.tta]], a.merge, 0.01)[:2] for p in pv]
P = FE.prep(fused, 0.06)
res = []
for c in (0.08, 0.1, 0.12):
    res.append(dict(conf=c, dedup_px=8, dedup_hard=0, dedup_tip=0, **FE.evaluate(P, c, 8)))
    for dp, dh, dt in itertools.product((8, 10, 12), (4, 5, 6, 7), (6, 10, 14, 20)):
        if dh >= dp: continue
        res.append(dict(conf=c, dedup_px=dp, dedup_hard=dh, dedup_tip=dt, **FE.evaluate(P, c, dp, dedup_hard=dh, dedup_tip=dt)))
res.sort(key=lambda x: -x["f1"])
for r in res[:6] + [x for x in res if x["dedup_tip"] == 0]:
    print({k: round(float(v), 4) for k, v in r.items()})
if a.out:
    Path(a.out).write_text(json.dumps(res))
