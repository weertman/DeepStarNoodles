#!/usr/bin/env python3
"""Student vs teacher on val (harness prediction files, CPU only): (a) agreement of the student's kept curves with the
teacher's kept curves (teacher as label, paper matcher, 4 / 8 px); (b) which GT arms each finds at 8 px / 4 px:
teacher-only, student-only, both. Shows how much of the teacher's advantage a student captured.

    python agree.py teacher_preds.json name=student_preds.json ... > out.json
"""
import json, sys
import numpy as np
sys.path.insert(0, "$CAMPAIGN/ours_hc")
import hc
from hc import _resample_polyline, cdist


def matched(dec, gt, tol):
    """paper matcher (greedy on sorted symmetric mean-NN Chamfer, dec resampled at 2 px): set of matched gt indices"""
    pairs = []
    for i, d in enumerate(dec):
        dd = _resample_polyline(np.asarray(d, float), spacing=2.0)
        for j, g in enumerate(gt):
            D = cdist(dd, g); pairs.append((0.5 * (D.min(1).mean() + D.min(0).mean()), i, j))
    pairs.sort(); ud, ug = set(), set()
    for c, i, j in pairs:
        if c > tol: break
        if i in ud or j in ug: continue
        ud.add(i); ug.add(j)
    return ug


def load(p):
    d = json.load(open(p))
    return {u: [np.asarray(a, float).reshape(-1, 2) for a in v if len(a) >= 2] for u, v in d.items()}


args = sys.argv[1:]
if args[0] == "--labels":           # e.g. a train subset (default: val)
    rows = [json.loads(l) for l in open(args[1])]; args = args[2:]
else:
    rows = hc.rows("val")
T = load(args[0]); out = {}
for spec in args[1:]:
    name, path = spec.split("=", 1); Sp = load(path); res = {}
    for tol in (4, 8):
        tp = fp = fn = 0; both = tonly = sonly = ngt = 0
        for r in rows:
            u = r["uid"]; gt = [np.asarray(g, float) for g in r["arms_gt"]]
            tcur = [_resample_polyline(t, spacing=2.0) for t in T[u]]
            m = hc._match(Sp[u], tcur, (tol,))[0]; tp += m[0]; fp += m[1]; fn += m[2]
            gs, gtch = matched(Sp[u], gt, tol), matched(T[u], gt, tol)
            both += len(gs & gtch); tonly += len(gtch - gs); sonly += len(gs - gtch); ngt += len(gt)
        p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        res[f"agree_{tol}"] = dict(p=round(p, 4), r=round(rc, 4), f1=round(2 * p * rc / max(p + rc, 1e-9), 4))
        res[f"gt_{tol}"] = dict(n_gt=ngt, both=both, teacher_only=tonly, student_only=sonly)
    out[name] = res
    print(name, json.dumps(res), flush=True)
