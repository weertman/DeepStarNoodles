"""Multi-scale test-time combination of cached raw DLC outputs (val): per-crop scale selection by the
predicted star size at the base scale, or union of both scales with Chamfer NMS.

    python combine_scales.py <dirA (base scale)> <dirB (upscaled)>   (each holds raw.pkl + postproc.json)
"""
import json, pickle, sys, itertools
import numpy as np
sys.path.insert(0, "/workspace/pb/methods/dlc/code")
import evaluate as ev
from predictor import poses_to_arms, resample, sym_chamfer

rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
for r in rows:
    r["_gt"] = [np.asarray(g, np.float32) for g in r["arms_gt"]]
A = [poses_to_arms(q, **json.load(open(sys.argv[1] + "/postproc.json"))) for q in pickle.load(open(sys.argv[1] + "/raw.pkl", "rb"))]
B = [poses_to_arms(q, **json.load(open(sys.argv[2] + "/postproc.json"))) for q in pickle.load(open(sys.argv[2] + "/raw.pkl", "rb"))]


def L(a):
    return np.linalg.norm(np.diff(a, axis=0), axis=1).sum()


def report(name, arms):
    f, p, r = ev.f1_of(rows, [[x for x, _ in a] for a in arms])
    print(f"{name:40s} F1 {f:.4f} P {p:.4f} R {r:.4f}", flush=True)
    return f


report("A only", A); report("B only", B)
size = [np.median([L(x) for x, _ in a]) if a else 0 for a in A]
for thr in ():
    report(f"select B if median arm len(A) < {thr}", [b if s < thr else a for a, b, s in zip(A, B, size)])
for dd, st in itertools.product((8, 10, 12, 15), (0.0, 0.45, 0.5, 0.55, 0.6)):
    out = []
    for a, b in zip(A, B):
        arms = sorted([x for x in a + b if x[1] >= st], key=lambda x: -x[1]); rs = [resample(x) for x, _ in arms]; keep = []
        for i in range(len(arms)):
            if all(sym_chamfer(rs[i], rs[j]) >= dd for j in keep):
                keep.append(i)
        out.append([arms[i] for i in keep])
    report(f"union NMS {dd}px score>={st}", out)
