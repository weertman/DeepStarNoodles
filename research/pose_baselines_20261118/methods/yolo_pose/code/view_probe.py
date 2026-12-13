#!/usr/bin/env python3
"""Score each cached raw view on its own (single view, best conf x dedup, fast evaluator).
    python view_probe.py --exp e012 [--stem best]"""
import argparse, json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import VIEWS  # noqa: E402
from fasteval import FastEval  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--exp", required=True); ap.add_argument("--stem", default="best")
a = ap.parse_args()
run = Path("/workspace/pb/methods/yolo_pose/runs") / a.exp
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
dih = pickle.loads((run / f"rawviews_{a.stem}_640_0.7_0.01.pkl").read_bytes())
rot = pickle.loads((run / f"rawrot_{a.stem}_640.pkl").read_bytes())
FE = FastEval(rows)
for vi, v in [(i, v) for i, v in enumerate(VIEWS[8][:2])] + [(8 + i, v) for i, v in enumerate(rot["views"][:3])]:
    cands = [(d[vi] if vi < 8 else r["pv"][j][vi - 8]) for j, (d, r) in enumerate(zip(dih, [rot] * len(dih)))] if False else None
    cands = [dih[j][vi] if vi < 8 else rot["pv"][j][vi - 8] for j in range(len(rows))]
    prepped = FE.prep(cands, min_conf=0.2)
    best = max((FE.evaluate(prepped, c, 7.0) | {"conf": c} for c in (0.3, 0.4, 0.5)), key=lambda m: m["f1"])
    print(v, {k: round(float(x), 4) for k, x in best.items()}, flush=True)
