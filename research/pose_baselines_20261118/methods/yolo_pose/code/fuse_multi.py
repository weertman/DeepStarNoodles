#!/usr/bin/env python3
"""Fuse cached raw 8-view predictions from several pickles (scales or models) and sweep conf x dedup.
    python fuse_multi.py --pkls a.pkl,b.pkl --tta 4 --merge 4 [--out res.json]
Each pickle contributes the views of VIEWS[tta]; the fused score is the sum over all members / total views.
"""
import argparse, itertools, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import VIEWS, fuse_views
from fasteval import FastEval
ap = argparse.ArgumentParser(); ap.add_argument("--pkls", required=True); ap.add_argument("--tta", default="4")
ap.add_argument("--merge", default="4"); ap.add_argument("--confs", default="0.06,0.08,0.1,0.12,0.14,0.16,0.2")
ap.add_argument("--dedup", default="7,8,9"); ap.add_argument("--out")
a = ap.parse_args()
pvs = [pickle.loads(Path(p).read_bytes()) for p in a.pkls.split(",")]
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
FE = FastEval(rows)
idxs = [{v: i for i, v in enumerate(VIEWS[len(pv[0])])} for pv in pvs]  # 8-view or 4-view caches
confs = [float(x) for x in a.confs.split(",")]
res = []
for nt, mp in itertools.product([int(x) for x in a.tta.split(",")], [float(x) for x in a.merge.split(",")]):
    fused = [fuse_views([pv[c][ix[v]] for pv, ix in zip(pvs, idxs) for v in VIEWS[nt]], mp, 0.01)[:2] for c in range(len(rows))]
    P = FE.prep(fused, min(confs))
    for c, dd in itertools.product(confs, [float(x) for x in a.dedup.split(",")]):
        res.append(dict(tta=nt, merge_px=mp, conf=c, dedup_px=dd, **FE.evaluate(P, c, dd)))
    b = max([r for r in res if r["tta"] == nt and r["merge_px"] == mp], key=lambda x: x["f1"])
    print({k: round(float(v), 4) for k, v in b.items()}, flush=True)
if a.out:
    Path(a.out).write_text(json.dumps(res))
