"""Per split-group breakdown of a val prediction file (what drives group-macro F1).
   venv/bin/python code/group_diag.py preds.json [preds_b.json]   (run from /workspace/pb/methods/keypoint_rcnn)"""
import json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "/workspace/pb/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]

def per_group(pf):
    pred = json.load(open(pf)); g = defaultdict(lambda: np.zeros(4)); fam = {}
    for r in rows:
        gt = [np.asarray(x, np.float32) for x in r["arms_gt"]]
        dec = [np.asarray(d, np.float32).reshape(-1, 2) for d in pred[r["uid"]]]
        m = match_arms([d for d in dec if len(d) >= 2], gt, 8.0)
        g[r["split_group_id"]] += [m["tp"], m["fp"], m["fn"], 1]; fam[r["split_group_id"]] = r["source_family"]
    return g, fam

def f1(v):
    return 2 * v[0] / (2 * v[0] + v[1] + v[2]) if v[0] else 0.0

ga, fam = per_group(sys.argv[1]); gb = per_group(sys.argv[2])[0] if len(sys.argv) > 2 else None
keys = sorted(ga, key=lambda k: f1(ga[k]))
print(f"groups {len(keys)}  gF1 {np.mean([f1(ga[k]) for k in keys]):.4f}" + (f"  b {np.mean([f1(gb[k]) for k in keys]):.4f}" if gb else ""))
for k in keys:
    v = ga[k]; s = f"{str(k)[:28]:28s} {fam[k][:14]:14s} crops {int(v[3]):3d} tp {int(v[0]):4d} fp {int(v[1]):3d} fn {int(v[2]):3d} F1 {f1(v):.3f}"
    if gb: s += f"  b {f1(gb[k]):.3f}"
    print(s)
