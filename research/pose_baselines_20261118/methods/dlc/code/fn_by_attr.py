"""Recall of a predictions file on val split by GT arm length bins and by source_family."""
import json, sys, collections, numpy as np
sys.path.insert(0, "/workspace/pb/core_snapshot")
from deepstarnoodles.evaluate_decode import match_arms
rows = [json.loads(l) for l in open("/workspace/pb/data/val.jsonl")]
pred = json.load(open(sys.argv[1]))
byL = collections.defaultdict(lambda: [0, 0]); byF = collections.defaultdict(lambda: [0, 0, 0])
for r in rows:
    gt = [np.asarray(g, np.float32) for g in r["arms_gt"]]
    arms = [np.asarray(a, np.float32) for a in pred[r["uid"]] if len(a) >= 2]
    m = match_arms(arms, gt, 8.0); mg = {j for _, j, _ in m["matches"]}
    for j, g in enumerate(gt):
        L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
        b = min(int(L // 40), 5)
        byL[b][0] += j in mg; byL[b][1] += 1
    f = r["source_family"]; byF[f][0] += len(mg); byF[f][1] += len(gt); byF[f][2] += len(arms)
for b in sorted(byL):
    print(f"len {40*b:3d}-{40*b+40:3d}px recall {byL[b][0]/byL[b][1]:.3f} n {byL[b][1]}")
for f, (tp, g, p) in sorted(byF.items(), key=lambda x: -x[1][1]):
    print(f"{f:30s} R {tp/g:.3f} P {tp/max(p,1):.3f} gt {g}")
