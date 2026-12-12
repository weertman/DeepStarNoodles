"""Arm-level union of two models' cached val outputs: keep every arm of model A, add an arm of model B only if
its score >= st and its symmetric Chamfer to every kept arm is >= dd px. Grid over (dd, st), scored on val.

    python union_models.py <dirA> <dirB>   (each holds raw.pkl + postproc.json; run with PB_ROOT=<B> off-pod)
"""
import json, os, pickle, sys, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from predictor import poses_to_arms, resample, sym_chamfer

PB = os.environ.get("PB_ROOT", "/workspace/pb")
rows = [json.loads(l) for l in open(f"{PB}/data/val.jsonl")]
for r in rows:
    r["_gt"] = [np.asarray(g, np.float32) for g in r["arms_gt"]]
A = [poses_to_arms(q, **json.load(open(sys.argv[1] + "/postproc.json"))) for q in pickle.load(open(sys.argv[1] + "/raw.pkl", "rb"))]
B = [poses_to_arms(q, **json.load(open(sys.argv[2] + "/postproc.json"))) for q in pickle.load(open(sys.argv[2] + "/raw.pkl", "rb"))]
f, p, r = ev.f1_of(rows, [[x for x, _ in a] for a in A]); print(f"A only F1 {f:.4f} P {p:.4f} R {r:.4f}")
f, p, r = ev.f1_of(rows, [[x for x, _ in a] for a in B]); print(f"B only F1 {f:.4f} P {p:.4f} R {r:.4f}")
RA = [[resample(x) for x, _ in a] for a in A]; RB = [[resample(x) for x, _ in b] for b in B]
D = [np.array([[sym_chamfer(rb, ra) for ra in ra_] for rb in rb_]).reshape(len(rb_), len(ra_)) for ra_, rb_ in zip(RA, RB)]
res = []
for dd, st in itertools.product((6, 8, 10, 12, 15, 20), (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    out = []
    for a, b, rb_, d in zip(A, B, RB, D):
        keep = [x for x, _ in a]; kr = []
        for i, (x, s) in enumerate(b):
            if s < st or (d.shape[1] and d[i].min() < dd) or any(sym_chamfer(rb_[i], rb_[j]) < dd for j in kr):
                continue
            keep.append(x); kr.append(i)
        out.append(keep)
    f, p, r = ev.f1_of(rows, out); res.append((f, p, r, dd, st))
for f, p, r, dd, st in sorted(res, reverse=True)[:6]:
    print(f"union dd {dd} st {st}: F1 {f:.4f} P {p:.4f} R {r:.4f}")
